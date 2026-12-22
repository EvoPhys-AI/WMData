__device__ double dot3(const double* a, const double* b) {
    return (a[0]*b[0]+a[1]*b[1])+a[2]*b[2];
}
extern "C" __global__ void pose_rotation(const double* poses, const int* active,
        double* rotations, int* errors, double* condition, long long n) {
    long long i = (long long)blockDim.x*blockIdx.x+threadIdx.x;
    if (i>=n || !active[i]) return;
    const double* p=poses+9*i;
    for (int k=0;k<9;k++) if (!isfinite(p[k])) {errors[i]=1;return;}
    double a[3],b[3],c[3];
    double norm=sqrt(dot3(p+3,p+3));
    bool unstable=norm<=2e-12 || norm<1e-150 || norm>1e150 || !isfinite(norm);
    if (norm<=1e-12) {errors[i]=2;return;}
    for(int k=0;k<3;k++) a[k]=p[k+3]/norm;
    double projection=dot3(a,p+6);
    for(int k=0;k<3;k++) b[k]=p[k+6]-projection*a[k];
    norm=sqrt(dot3(b,b));
    condition[i]=sqrt(dot3(p+6,p+6))/norm;
    if (unstable || !isfinite(condition[i]) || norm<=2e-12 || norm>1e150) condition[i]=1./0.;
    if(norm<=1e-12) {errors[i]=3;return;}
    for(int k=0;k<3;k++) b[k]/=norm;
    c[0]=a[1]*b[2]-a[2]*b[1];
    c[1]=a[2]*b[0]-a[0]*b[2];
    c[2]=a[0]*b[1]-a[1]*b[0];
    for(int k=0;k<3;k++) {rotations[9*i+k]=a[k];rotations[9*i+3+k]=b[k];rotations[9*i+6+k]=c[k];}
}
extern "C" __global__ void pose_velocity(const double* poses,const double* rotations,
        const int* active,const long long* times,const double* limit,
        double* velocity,int* known,const double* condition,int* boundary,long long n,
        double rotation_limit,double translation_limit) {
    long long i=(long long)blockDim.x*blockIdx.x+threadIdx.x;
    if(i==0 || i>=n || !active[i] || !active[i-1]) return;
    long long delta=times[i]-times[i-1];
    if(delta>*limit) return;
    const double *a=rotations+9*(i-1),*b=rotations+9*i;
    double trace=(dot3(a,b)+dot3(a+3,b+3))+dot3(a+6,b+6);
    double cosine=fmin(1.,fmax(-1.,(trace-1.)/2.));
    double seconds=delta/1e9, displacement[3];
    for(int k=0;k<3;k++) displacement[k]=poses[9*i+k]-poses[9*(i-1)+k];
    velocity[2*i]=acos(cosine)*(180./3.14159265358979323846)/seconds;
    velocity[2*i+1]=sqrt(dot3(displacement,displacement))/seconds;
    // Conservative FP64 roundoff envelope, expanded by Gram-Schmidt's
    // condition number. acos bounds also cover its singular slope near +/-1.
    double uncertainty=64.*2.2204460492503131e-16*(1.+condition[i-1]+condition[i]);
    double lower=acos(fmin(1.,cosine+uncertainty))*(180./3.14159265358979323846)/seconds;
    double upper=acos(fmax(-1.,cosine-uncertainty))*(180./3.14159265358979323846)/seconds;
    double translation_guard=64.*2.2204460492503131e-16*fmax(velocity[2*i+1],translation_limit);
    boundary[i]=!isfinite(uncertainty) || uncertainty>=1e-4 ||
        (rotation_limit>=lower && rotation_limit<=upper) ||
        fabs(velocity[2*i+1]-translation_limit)<=translation_guard ||
        !isfinite(velocity[2*i]) || !isfinite(velocity[2*i+1]);
    known[i]=1;
}
extern "C" __global__ void pose_intervals(const long long* times,const long long* rgb,
        const double* velocity,const int* known,int* flags,double* maxima,
        long long n,long long m,double rotation_limit,double translation_limit) {
    long long i=(long long)blockDim.x*blockIdx.x+threadIdx.x;
    if(i==0 || i>=m || rgb[i-1]<times[0] || rgb[i]>times[n-1]) return;
    // upper_bound(left), lower_bound(right): every overlapping pose edge.
    long long lo=0,hi=n;
    while(lo<hi) {long long mid=lo+(hi-lo)/2;if(times[mid]<=rgb[i-1]) lo=mid+1;else hi=mid;}
    long long first=lo;
    lo=0;hi=n;
    while(lo<hi) {long long mid=lo+(hi-lo)/2;if(times[mid]<rgb[i]) lo=mid+1;else hi=mid;}
    long long last=lo;
    if(first>last || first>=n) return;
    double rotation=velocity[2*first],translation=velocity[2*first+1];
    for(long long j=first;j<=last;j++) {
        if(!known[j]) return;
        // Match Python max's ordered comparisons, including a pathological
        // NaN first value from the CPU boundary reference.
        if(velocity[2*j]>rotation) rotation=velocity[2*j];
        if(velocity[2*j+1]>translation) translation=velocity[2*j+1];
    }
    maxima[2*i]=rotation;maxima[2*i+1]=translation;
    flags[i]=rotation<=rotation_limit && translation<=translation_limit;
}
