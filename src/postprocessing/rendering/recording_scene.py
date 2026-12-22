"""Optional measured-table context; general recordings never instantiate demo cubes."""
import xml.etree.ElementTree as ET


def recording_scene_xml(background='none'):
    if background == 'table':
        from common.paths import SCENE_ASSETS_DIR
        from postprocessing.rendering.xml import _expanded_xml
        root = _expanded_xml(SCENE_ASSETS_DIR / 'test_scene/scene.xml')
        for parent in root.iter():
            for child in list(parent):
                if child.tag == 'body' and child.get('name', '').startswith('cube_'):
                    parent.remove(child)
        root.set('model', 'recording_with_measured_table')
        return root
    if background != 'none':
        raise ValueError('Recording background must be none or table')
    return ET.fromstring('''<mujoco model="recording">
      <option gravity="0 0 -9.81"/>
      <visual><global offwidth="1200" offheight="900"/>
        <headlight ambient=".4 .4 .4" diffuse=".7 .7 .7"/></visual>
      <asset/>
      <worldbody><light pos="-2 -3 4" dir=".4 .5 -1"/>
        <geom name="floor" type="plane" size="5 5 .05" rgba=".2 .22 .24 1"/>
      </worldbody></mujoco>''')


def observer_camera(model, data, arrays, body_mesh=None, background='none'):
    import mujoco
    import numpy as np
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.distance, camera.azimuth, camera.elevation = 2.4, 135, -22
    points = []
    if background == 'table':
        from postprocessing.rendering.table_scene import inspection_camera
        camera = inspection_camera(model, data)
        table = data.geom_xpos[model.geom('table_top').id]
        points.extend([table + [-.6, -.6, -.85], table + [.6, .6, .05]])
    if body_mesh is not None:
        if body_mesh.joints is not None:
            upper = body_mesh.joints[:, [0, 3, 6, 9, 12, 15, 16, 17, 18, 19, 20, 21]].reshape(-1, 3)
        else:
            upper = body_mesh.vertices[::max(1, len(body_mesh.vertices)//30)].reshape(-1, 3)
        finite = upper[np.isfinite(upper).all(axis=1)]
        if len(finite):
            points.extend([finite.min(axis=0) - [.1, .1, .1], finite.max(axis=0) + [.1, .1, .25]])
    elif background == 'none':
        positions = arrays['mocap_camera'][:, :3, 3]
        finite = positions[np.isfinite(positions).all(axis=1)]
        if len(finite):
            points.extend([finite.min(axis=0), finite.max(axis=0)])
    if points:
        lower, upper = np.min(points, axis=0), np.max(points, axis=0)
        camera.lookat[:] = (lower + upper) / 2
        camera.distance = max(2.4, float(np.max(upper - lower)) * 1.8)
    return camera
