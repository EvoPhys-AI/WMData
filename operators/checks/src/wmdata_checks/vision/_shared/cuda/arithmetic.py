import cupy as cp
import numpy as np
def double(value):
    return value.astype(cp.float64,copy=False)

def stack_scalars(values):
    output=cp.empty(len(values),dtype=cp.result_type(*values))
    for index,value in enumerate(values):
        output[index]=value
    return output

def host_values(values):
    names=list(values)
    packed=cp.stack([double(values[name]) for name in names]).get()
    return dict(zip(names,map(float,packed)))

def gray(image):
    value=image.astype(cp.float32)
    return value[...,0]*0.2126+value[...,1]*0.7152+value[...,2]*0.0722

def coarse_mean(image,max_side):
    height,width=image.shape
    step=max(1,round(max(height,width)/max_side))
    h,w=(height//step)*step,(width//step)*step
    if h<2 or w<2:
        return image.astype(cp.float32,copy=False)
    return image[:h,:w].reshape(h//step,step,w//step,step).mean(axis=(1,3),dtype=cp.float32)

def laplacian_variance(image):
    if min(image.shape)<3:
        return cp.asarray(0,dtype=cp.float64)
    lap=image[1:-1,:-2]+image[1:-1,2:]+image[:-2,1:-1]+image[2:,1:-1]-4.0*image[1:-1,1:-1]
    return double(lap.var())

def edge_fraction(image,threshold):
    horizontal=cp.abs(cp.diff(image,axis=1))
    vertical=cp.abs(cp.diff(image,axis=0))
    edges=cp.zeros(image.shape,dtype=cp.bool_)
    edges[:,1:]|=horizontal>=threshold
    edges[:,:-1]|=horizontal>=threshold
    edges[1:,:]|=vertical>=threshold
    edges[:-1,:]|=vertical>=threshold
    return edges.mean()

def tiles(image,grid):
    return [tile for rows in cp.array_split(image,min(grid,image.shape[0]),axis=0)
            for tile in cp.array_split(rows,min(grid,image.shape[1]),axis=1)]

def screen_percentiles(image):
    ordered=cp.sort(image.ravel())
    values=[]
    for fraction in (0.01,0.99):
        position=(ordered.size-1)*fraction
        index=int(position)
        weight=position-index
        lower,upper=double(ordered[index]),double(ordered[min(index+1,ordered.size-1)])
        values.append(lower+(upper-lower)*weight)
    return stack_scalars(values)
