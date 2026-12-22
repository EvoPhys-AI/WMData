#include <cuda_runtime.h>
extern "C" __global__ void bone_flags(double* values, int count, double absolute_gate, double relative_gate, double minimum_length) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=count)return;
 double* row=values+(long long)i*124;
 for(int bone=0;bone<20;++bone){
  double a=row[23+bone*4], b=row[24+bone*4], delta=row[25+bone*4], relative=row[26+bone*4];
  row[103+bone]=(delta>absolute_gate && relative>relative_gate ? 1:0)+(a<minimum_length || b<minimum_length ? 2:0);
 }
}
