"""Simulated ink on the visible material surface. Only the renderer knows the vertices."""
import mujoco as mj
import numpy as np
from dual_arm import X_AXIS

W,H=192,640
DIST=.25
FOV=12.
SCALE=2*DIST*1000*np.tan(np.deg2rad(FOV/2))/H

class GaugeCamera:
    def __init__(self,m,surface=1):
        self.m=m
        self.surface=surface
        self.ren=mj.Renderer(m,height=H,width=W)
        self.cam=mj.MjvCamera()
        mj.mjv_defaultFreeCamera(m,self.cam)
        self.cam.lookat[:]=[X_AXIS,.53338,.340]
        self.cam.distance,self.cam.azimuth,self.cam.elevation=DIST,90,0
    def image(self,d):
        m=self.m
        v=d.flexvert_xpos.reshape(25,5,2,3)
        # Camera looks from -Y. The table handoff reverses the material normal.
        g=m.vis.global_
        old=g.fovy
        g.fovy=FOV
        self.ren.update_scene(d,camera=self.cam)
        g.fovy=old
        sc=self.ren.scene
        sc.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
        sc.flags[mj.mjtRndFlag.mjRND_FOG]=0
        for i,j in [(10,11),(14,13)]:
            band=.875*v[i,:,self.surface]+.125*v[j,:,self.surface]
            for a,b in zip(band[:-1],band[1:]):
                geom=sc.geoms[sc.ngeom]
                mj.mjv_initGeom(geom,mj.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),np.zeros(3),np.eye(3).ravel(),np.array([1.,.12,.01,1.],np.float32))
                # Decorative only. Offset over the flex contact skin, no forces.
                mj.mjv_connector(geom,mj.mjtGeom.mjGEOM_CAPSULE,.00027,a-[0,.00062,0],b-[0,.00062,0])
                geom.emission=.65
                sc.ngeom+=1
        return self.ren.render().copy()
    def close(self):self.ren.close()
