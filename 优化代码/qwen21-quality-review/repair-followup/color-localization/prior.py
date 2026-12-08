"""Conservative part localization from hue seeds within a scene region."""
import cv2
import numpy as np


def components(mask, size):
    _,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    ids=[i for i,row in enumerate(stats) if i and row[4]>=size]
    return labels,ids


def locate_purple(rgb, *, side="left", part="visible_color_error"):
    if part not in ("visible_color_error","cup_body"):
        return None,"unsupported_part_geometry"
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    h,s,v=cv2.split(hsv)
    width=rgb.shape[1]
    columns=np.arange(width)[None,:]
    roi=columns<round(width*.61) if side=="left" else columns>=round(width*.39)
    core=(h>=139)&(h<=170)&(s>=54)&(v>=38)&roi
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))
    labels,ids=components(cv2.morphologyEx(core.astype(np.uint8),cv2.MORPH_CLOSE,kernel),900)
    if len(ids)!=1:
        return None,"missing_or_ambiguous_instance"
    seed=labels==ids[0]
    x,y,w,ht=cv2.boundingRect(seed.astype(np.uint8))
    if min(w,ht)<20 or not .004<seed.mean()<.15:
        return None,"implausible_instance"
    if part=="cup_body":
        # A tall, nearly straight-sided body has persistent vertical support;
        # side loops have shorter occupancy. Reject inconsistent geometry.
        ys,xs=np.where(seed)
        columns=seed.sum(axis=0)
        persistent=columns>=max(.75*ht,.88*columns.max())
        xx=np.flatnonzero(persistent)
        if len(xx)<30 or np.any(np.diff(xx)!=1) or len(xx)<.45*w or len(xx)>.90*w:
            return None,"unreliable_body_handle_split"
        body=seed & persistent[None,:]
        if (seed & ~body).sum()<.05*seed.sum():
            return None,"no_distinct_protected_handle"
        return body,"straight_body_localized"
    # Keep expansion local to the unique seed instead of recoloring every similar hue.
    distance=cv2.distanceTransform(np.uint8(~seed),cv2.DIST_L2,5)
    color=(h>=112)&(h<=176)&(s>=38)&(v>=27)&roi
    radius=min(34,max(9,round(min(w,ht)*.19)))
    grow=color & (distance<=radius)
    labels,ids=components(grow|seed,600)
    matches=[i for i in ids if np.any((labels==i)&seed)]
    if len(matches)!=1:
        return None,"disconnected_candidate"
    return grow & (labels==matches[0]),"localized"


def lab_recolor(rgb, mask, target_rgb):
    original=cv2.cvtColor(rgb.astype(np.float32)/255,cv2.COLOR_RGB2LAB)
    target=cv2.cvtColor(np.asarray(target_rgb,np.float32).reshape(1,1,3)/255,cv2.COLOR_RGB2LAB)[0,0]
    lab=original.copy()
    selected=original[mask]
    center=np.median(selected,axis=0)
    delta=target-center
    lab[mask,1:]=target[1:]+.30*(selected[:,1:]-center[1:])
    if np.linalg.norm(target[1:])<12:
        lab[mask,0]=np.clip(85+.9*(selected[:,0]-center[0]),0,99)
    else:
        lab[mask,0]=np.clip(selected[:,0]+np.clip(delta[0],-10,10)*.35,0,100)
    colored=cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)*255
    distance=cv2.distanceTransform(mask.astype(np.uint8),cv2.DIST_L2,5)
    alpha=np.clip(distance/2.75,0,1)
    out=rgb.copy()
    out[mask]=np.uint8(np.rint(rgb[mask]*(1-alpha[mask,None])+colored[mask]*alpha[mask,None]))
    return out,alpha
