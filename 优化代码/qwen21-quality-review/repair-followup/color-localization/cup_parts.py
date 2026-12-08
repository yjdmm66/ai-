"""Estimate an opening and its rim from the top of a unique cup candidate."""
import cv2
import numpy as np
from prior import locate_purple


def ellipse_masks(shape,cx,cy,rx,ry,rim=4):
    if rx <= 2*rim or ry <= 2*rim:
        raise ValueError("Opening is too small to split reliably")
    ys,xs=np.ogrid[:shape[0],:shape[1]]
    exterior=((xs-cx)/rx)**2+((ys-cy)/ry)**2<=1
    inside=((xs-cx)/(rx-rim))**2+((ys-cy)/(ry-rim))**2<=1
    return inside,exterior&~inside


def locate_parts(image):
    candidate,status=locate_purple(image)
    if candidate is None:
        return None,status
    x,y,w,h=cv2.boundingRect(candidate.astype(np.uint8))
    if not (85<=w<=360 and h>=.22*w):
        return None,"unreliable_opening_extent"
    # Fit the upper arc against the source image gradient. The search envelope
    # comes from the color candidate and stays independent of evaluation labels.
    gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
    gx=cv2.Sobel(gray,cv2.CV_32F,1,0)
    gy=cv2.Sobel(gray,cv2.CV_32F,0,1)
    grad=cv2.magnitude(gx,gy)
    theta=np.linspace(np.pi*1.03,np.pi*1.97,84)
    ct,st=np.cos(theta),np.sin(theta)
    options=[]
    for dx in (-10,-5,0,5,10):
        for dy in (-7,-3,0,3,7):
            for width in (.48,.52,.56):
                for height in (.115,.145,.175):
                    rx,ry=w*width,w*height
                    cx=x+w/2+dx
                    cy=y+ry+dy
                    px=np.rint(cx+ct*rx).astype(int)
                    py=np.rint(cy+st*ry).astype(int)
                    if min(px.min(),py.min())<0 or px.max()>=grad.shape[1] or py.max()>=grad.shape[0]:
                        continue
                    energy=float(np.mean(np.minimum(grad[py,px],170)))
                    options.append((energy-.17*(abs(dx)+abs(dy)),(cx,cy,rx,ry)))
    if not options:
        return None,"uncertain_opening"
    score,ellipse=max(options)
    if score<30:
        return None,"weak_opening_edge"
    inside,rim=ellipse_masks(candidate.shape,*ellipse)
    columns=np.arange(candidate.shape[1])[None,:]
    for half in (columns<ellipse[0],columns>=ellipse[0]):
        segment=inside&half
        if not segment.any() or (candidate&segment).sum()/segment.sum()<.60:
            return None,"opening_partially_occluded_or_unconfirmed"
    lower=np.indices(candidate.shape,sparse=True)[0] >= ellipse[1]-5
    body=candidate & ~(inside|rim) & lower
    return dict(mouth=inside,rim=rim,body=body,handle=np.zeros_like(candidate),
                candidate=candidate,ellipse=ellipse,score=score,handle_status="not_localized"),"localized"
