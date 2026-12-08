"""Offline candidate for visible cup instances and image-guided rim boundaries."""
import cv2
import numpy as np
from cup_parts import locate_parts, ellipse_masks


def instance_mask(rgb, found):
    cx,cy,rx,ry=found["ellipse"]
    seed=found["candidate"]
    y,x=np.ogrid[:rgb.shape[0],:rgb.shape[1]]
    # A localized opening sets a search window. GrabCut uses the original
    # pixels and foreground seeds to estimate the visible object in that window.
    window=(abs(x-cx)<=1.16*rx)&(y>=cy-1.3*ry)&(y<=cy+3.6*rx)
    core=cv2.erode(seed.astype(np.uint8),np.ones((7,7),np.uint8)).astype(bool)&window
    if not core.any():
        return None
    bx,by,w,h=cv2.boundingRect(window.astype(np.uint8))
    crop=np.s_[max(0,by-12):by+h+12,max(0,bx-12):bx+w+12]
    labels=np.full(core[crop].shape,cv2.GC_BGD,np.uint8)
    labels[window[crop]]=cv2.GC_PR_BGD
    labels[(seed&window)[crop]]=cv2.GC_PR_FGD
    labels[core[crop]]=cv2.GC_FGD
    cv2.grabCut(rgb[crop].copy(),labels,None,np.zeros((1,65)),np.zeros((1,65)),2,cv2.GC_INIT_WITH_MASK)
    mask=np.zeros_like(core)
    mask[crop]=(labels==cv2.GC_FGD)|(labels==cv2.GC_PR_FGD)
    _,labels=cv2.connectedComponents(mask.astype(np.uint8))
    connected=mask&np.isin(labels,np.unique(labels[core]))
    if connected.sum()>3.5*seed.sum():
        return None
    return connected


def rim_from_image(rgb, ellipse):
    cx,cy,rx,ry=ellipse
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    gx=cv2.Sobel(gray,cv2.CV_32F,1,0)
    gy=cv2.Sobel(gray,cv2.CV_32F,0,1)
    angle=np.linspace(0,2*np.pi,144,endpoint=False)
    ux,uy=np.cos(angle),np.sin(angle)
    normal_x,normal_y=ux/rx,uy/ry
    norm=np.hypot(normal_x,normal_y)
    normal_x,normal_y=normal_x/norm,normal_y/norm
    base_x,base_y=cx+rx*ux,cy+ry*uy
    offsets=np.arange(-5,6)
    xs=np.rint(base_x[:,None]+normal_x[:,None]*offsets).astype(int)
    ys=np.rint(base_y[:,None]+normal_y[:,None]*offsets).astype(int)
    if xs.min()<0 or ys.min()<0 or xs.max()>=gray.shape[1] or ys.max()>=gray.shape[0]:
        return None
    quality=abs(gx[ys,xs]*normal_x[:,None]+gy[ys,xs]*normal_y[:,None])-6*abs(offsets)
    selected=quality.argmax(axis=1)
    confidence=quality[np.arange(len(angle)),selected]
    if np.mean(confidence>=35)<.75:
        return None
    correction=np.where(confidence>=35,offsets[selected],0)
    correction=np.median(np.stack([np.roll(correction,i) for i in (-2,-1,0,1,2)]),axis=0)
    outer=np.stack((base_x+correction*normal_x,base_y+correction*normal_y),axis=1)
    inner=outer-4*np.stack((normal_x,normal_y),axis=1)
    hole=np.zeros(gray.shape,np.uint8)
    full=hole.copy()
    cv2.fillPoly(full,[np.rint(outer).astype(np.int32)],1)
    cv2.fillPoly(hole,[np.rint(inner).astype(np.int32)],1)
    return hole.astype(bool),(full>0)&(hole==0)


def mask_for(rgb, target, *, refine_rim=False):
    found,status=locate_parts(rgb)
    if found is None:
        return None,status
    support=instance_mask(rgb,found)
    if support is None:
        return None,"cup_extent_unconfirmed"
    mouth,rim=found["mouth"],found["rim"]
    if refine_rim:
        contour=rim_from_image(rgb,found["ellipse"])
        if contour is None:
            return None,"rim_unconfirmed"
        mouth,rim=contour
    y=np.arange(rgb.shape[0])[:,None]
    body=support&~(mouth|rim)&(y>=found["ellipse"][1]-5)
    parts={"body":body,"mouth":mouth,"rim":rim}
    if target not in parts:
        return None,"part_unconfirmed"
    hue,saturation,value=cv2.split(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV))
    wrong=(hue>=112)&(hue<=176)&(saturation>=38)&(value>=27)
    result=support&parts[target]&wrong
    assert not (result & np.logical_or.reduce([m for k,m in parts.items() if k!=target])).any()
    return (result,"localized") if result.any() else (None,"no_confirmed_color_error")
