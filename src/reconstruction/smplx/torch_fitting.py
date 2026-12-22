"""Batched CUDA/CPU marker-to-SMPL-X fitting with a frozen VPoser v2 prior.

This experimental PyTorch fitter uses surface marker optimization with a body
pose prior. Marker attachments are the explicit layout vertices plus skin offsets;
attachments are calibrated within a bounded neighborhood on the surface.
This version does not model soft-tissue dynamics.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from reconstruction.smplx.anatomy import LOWER_BODY_JOINTS
from reconstruction.smplx.glass_head import EYE_MIDPOINT_HEIGHT_M
from reconstruction.smplx.torch_data import error_statistics, rigid_initialization


@dataclass(frozen=True)
class FitSettings:
    num_betas: int = 16
    fit_shape: bool = False
    imu_tilt_weight: float = 1.0
    imu_tilt_sigma_deg: float = 5.0
    calibration_frames: int = 12
    calibration_iterations: int = 250
    pose_iterations: int = 200
    polish_iterations: int = 30
    batch_size: int = 128
    overlap: int = 8
    learning_rate: float = 0.03
    marker_scale_m: float = 0.01
    latent_weight: float = 0.01
    shape_weight: float = 0.1
    marker_calibration_rounds: int = 2
    marker_radius_m: float = 0.08
    head_weight: float = 0.1
    refine_head: bool = True
    hand_weight: float = 0.01
    temporal_weight: float = 0.0001
    upper_body_only: bool = True
    optimize_fingers: bool = False
    hand_pca_components: int = 6
    seed: int = 100
    head_only: bool = False
    head_surface_weight: float = 0.1
    head_surface_tolerance_m: float = 0.005
    joint_limit_weight: float = 100.0
    acceleration_weight: float = 0.0002

    def validate(self):
        if not 1<=self.hand_pca_components<=45:raise ValueError('Hand PCA components must be in [1,45]')
        if any(v < 1 for v in (self.num_betas, self.calibration_frames,
                              self.calibration_iterations, self.pose_iterations, self.batch_size)):
            raise ValueError("Shape dimensions, iterations, calibration frames and batch size must be positive")
        if self.marker_calibration_rounds < 0 or not 0 < self.marker_radius_m <= 0.15:
            raise ValueError("Invalid marker calibration rounds or surface search radius")
        if self.polish_iterations < 0 or not 0 <= self.overlap < self.batch_size:
            raise ValueError("Invalid LBFGS iteration count or window overlap")
        values = (self.learning_rate, self.marker_scale_m, self.latent_weight,
                  self.shape_weight, self.hand_weight, self.temporal_weight, self.head_weight, self.imu_tilt_weight,
                  self.head_surface_weight, self.head_surface_tolerance_m, self.joint_limit_weight,self.acceleration_weight)
        if not np.isfinite(self.imu_tilt_sigma_deg) or self.imu_tilt_sigma_deg <= 0:
            raise ValueError("IMU tilt scale must be finite and positive")
        if not all(np.isfinite(v) and v >= 0 for v in values) or min(values[:2]) <= 0:
            raise ValueError("Loss weights must be finite and nonnegative; learning rate and marker scale positive")


def select_device(requested: str = "auto") -> torch.device:
    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be auto, cpu or cuda")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; activate mocap_torch and check the NVIDIA driver")
    device = torch.device("cuda" if requested == "auto" and torch.cuda.is_available() else
                          "cpu" if requested == "auto" else requested)
    if device.type == "cuda":
        # Verify execution, not just device enumeration (e.g. unsupported GPU architecture).
        value = torch.ones(8, device=device, requires_grad=True)
        value.square().sum().backward()
        torch.cuda.synchronize()
    return device


def masked_marker_loss(predicted, observed, valid, scale):
    """Pseudo-Huber marker loss; missing/NaN observations never enter arithmetic."""
    safe = torch.where(valid[..., None], observed, predicted.detach())
    squared = ((predicted - safe) / scale).square().sum(dim=-1)
    robust = 2 * (torch.sqrt(1 + squared) - 1)
    return robust[valid].mean() if valid.any() else predicted.sum() * 0


def temporal_loss(body_rotations, translations, hand_pose, times):
    """Velocity regularization uses source time deltas, including skipped rows."""
    if len(times) < 2:
        return translations.sum() * 0
    dt = times.diff()
    if torch.any(dt <= 0):
        raise ValueError("Source sample times must be strictly increasing")
    body_velocity = body_rotations.diff(dim=0) / dt[:, None, None, None]
    hand_velocity = hand_pose.diff(dim=0) / dt[:, None]
    translation_velocity = translations.diff(dim=0) / dt[:, None]
    return body_velocity.square().mean() + hand_velocity.square().mean() + translation_velocity.square().mean()


def upper_body_joint_limit_loss(rotations):
    """Soft local spine/neck/head limits; allow the whole chain to share motion.

    These conservative reconstruction priors are not measured joint limits.
    Local SMPL-X axes are X=pitch, Y=turn, Z=side bend near neutral.
    """
    selected=rotations[:,[2,5,8,11,14]]
    vector=torch.stack((selected[...,2,1]-selected[...,1,2],
                        selected[...,0,2]-selected[...,2,0],
                        selected[...,1,0]-selected[...,0,1]),dim=-1)/2
    sine=torch.linalg.vector_norm(vector,dim=-1).clamp_min(1e-7)
    cosine=((selected.diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2).clamp(-1,1)
    angle=torch.atan2(sine,cosine)
    axis_angle=vector*(angle/sine)[...,None]
    limits=rotations.new_tensor(np.deg2rad([[35,30,25]]*3+[[35,45,20],[40,65,25]]))
    excess=torch.relu(axis_angle.abs()-limits)
    return (excess/np.deg2rad(10.)).square().mean()


def acceleration_loss(rotations,translations,times):
    if len(times)<3:return translations.sum()*0
    dt=times.diff().to(rotations.dtype)
    if torch.any(dt<=0):raise ValueError('Source sample times must be strictly increasing')
    velocity=rotations.diff(dim=0)/dt[:,None,None,None]
    centre_dt=(dt[1:]+dt[:-1])/2
    linear=translations.diff(dim=0)/dt[:,None]
    return (velocity.diff(dim=0)/centre_dt[:,None,None,None]).square().mean()+(linear.diff(dim=0)/centre_dt[:,None]).square().mean()


class SurfaceMarkerModel(nn.Module):
    def __init__(self, model_path, prior, observations, settings, device):
        super().__init__()
        import smplx

        self.body = smplx.SMPLXLayer(
            str(model_path), ext="npz", gender="neutral", num_betas=settings.num_betas,
            use_pca=False, flat_hand_mean=False, use_face_contour=False,
        ).to(device).eval().requires_grad_(False)
        self.prior = prior
        self.head_imu = getattr(observations, "head_imu", None)
        self.head_glasses = getattr(observations, 'head_glasses', None)
        if self.head_glasses is not None:
            for name in ('rotations','positions','valid','weights'):
                value=getattr(self.head_glasses,name)
                dtype=torch.bool if name=='valid' else torch.float32
                self.register_buffer('glass_head_'+name,torch.as_tensor(value,device=device,dtype=dtype))
            self.register_buffer('glass_bridge_vertices',torch.as_tensor(self.head_glasses.bridge_vertices,device=device,dtype=torch.long))
            self.register_buffer('glass_bridge_weights',torch.as_tensor(self.head_glasses.bridge_weights,device=device,dtype=torch.float32))
        chain, joint = [], 15
        parents = self.body.parents.cpu().numpy()
        while joint > 0:
            chain.append(joint)
            joint = int(parents[joint])
        self.head_chain = tuple(reversed(chain))
        self.register_buffer("vertex_ids", torch.as_tensor(observations.vertex_ids, device=device))
        self.register_buffer("skin_offsets", torch.as_tensor(observations.skin_offsets, device=device, dtype=torch.float32))
        free = torch.ones(21, device=device, dtype=torch.bool)
        if settings.upper_body_only:
            free[[j - 1 for j in LOWER_BODY_JOINTS]] = False
        self.register_buffer("body_free", free)
        hand_free = torch.tensor([
            settings.optimize_fingers and "finger_left" in observations.marker_types,
            settings.optimize_fingers and "finger_right" in observations.marker_types,
        ], device=device, dtype=torch.float32)
        if settings.optimize_fingers and not hand_free.any():
            raise ValueError("Finger fitting requires explicitly mapped finger_left/finger_right markers")
        self.register_buffer("hand_free", hand_free.view(1, 2, 1))
        self.register_buffer("hand_mean", torch.stack((self.body.left_hand_mean, self.body.right_hand_mean)))
        # A low-dimensional learned hand subspace avoids fitting 45 arbitrary
        # joint angles from a handful of dorsal finger markers.
        with np.load(model_path) as hand_model:
            bases=np.stack([hand_model['hands_components'+side][:settings.hand_pca_components]
                            for side in ('l','r')])
        projection=np.swapaxes(bases,-1,-2)@np.linalg.pinv(np.swapaxes(bases,-1,-2))
        self.register_buffer('hand_projection',torch.as_tensor(projection,device=device,dtype=torch.float32))
        faces = self.body.faces_tensor.detach().cpu().numpy()
        head_mask=self.body.lbs_weights[:,15].detach().cpu().numpy()>.5
        self.register_buffer('head_surface_faces',torch.as_tensor(faces[head_mask[faces].all(axis=1)],device=device))
        eye_mask=self.body.lbs_weights[:,[23,24]].sum(dim=1)>.5
        self.register_buffer('eyeball_vertex_ids',torch.nonzero(eye_mask,as_tuple=False).reshape(-1))
        marker_faces = [faces[np.flatnonzero(np.any(faces == vertex, axis=1))[0]]
                        for vertex in observations.vertex_ids]
        barycentric = np.asarray([[float(v == original) for v in face]
                                 for face, original in zip(marker_faces, observations.vertex_ids)])
        self.register_buffer("marker_faces", torch.as_tensor(np.asarray(marker_faces), device=device))
        self.register_buffer("marker_barycentric", torch.as_tensor(barycentric, device=device, dtype=torch.float32))
        self.has_offsets = bool(np.any(observations.skin_offsets))
        self.anatomical_constraints = getattr(observations, "anatomical_constraints", {})
        self.labels = observations.labels if hasattr(observations, "labels") else ()
        self.head_refinement_active = settings.refine_head and (self.head_imu is not None or {"HeadTop", "HeadSide", "HeadFront"}.issubset(set(self.labels)))
        # Enforce the midline even before the first shape/pose iteration.
        from reconstruction.smplx.head_constraints import fit_midline_attachment
        rest = self.body.v_template.detach().cpu().numpy()
        for marker, label in enumerate(self.labels):
            rule = self.anatomical_constraints.get(label, {})
            if rule.get("region") == "forehead_midline_hairline":
                candidates = self._attachment_candidates(marker, rest, 0.08)
                face, bary, _ = fit_midline_attachment(rest[None, faces[candidates]],
                    rest[observations.vertex_ids[marker]][None], rest[faces[candidates]],
                    x=rule.get("midline_x_m", 0.0))
                self.marker_faces[marker].copy_(torch.as_tensor(faces[candidates[face]], device=device))
                self.marker_barycentric[marker].copy_(torch.as_tensor(bary, device=device))

    def _attachment_candidates(self, marker, rest, radius):
        from reconstruction.smplx.head_constraints import head_region_mask
        vertex = int(self.vertex_ids[marker])
        faces = self.body.faces_tensor.cpu().numpy()
        near = np.linalg.norm(rest-rest[vertex], axis=-1) <= radius
        rule = self.anatomical_constraints.get(self.labels[marker], {}) if self.labels else {}
        if rule:
            near &= head_region_mask(rest, self.body.lbs_weights.cpu().numpy(), rule["region"])
            candidates = np.flatnonzero(near[faces].all(axis=1))
        else:
            candidates = np.unique(np.concatenate((np.flatnonzero(near[faces].all(axis=1)),
                np.flatnonzero(np.any(faces == vertex, axis=1)))))
        if not len(candidates):
            raise ValueError(f"No surface triangles satisfy anatomical marker constraint for {self.labels[marker]}")
        return candidates

    def anatomical_loss(self, betas):
        rest = self.body.v_template + torch.einsum("vcn,bn->bvc", self.body.shapedirs, betas)
        terms = []
        for marker, label in enumerate(self.labels):
            rule = self.anatomical_constraints.get(label, {})
            if rule.get("region") == "forehead_midline_hairline":
                point = (rest[:, self.marker_faces[marker]] * self.marker_barycentric[marker, :, None]).sum(dim=1)
                terms.append(((point[:, 0] - rule.get("midline_x_m", 0.0)) / 0.002).square().mean())
        return torch.stack(terms).mean() if terms else betas.sum() * 0

    def outside_head_loss(self, vertices, observed, valid, settings):
        """Weak scalp preference with tolerance, never a hard outside barrier."""
        terms=[]
        triangles=vertices[:,self.head_surface_faces]
        centres=triangles.mean(dim=2)
        normals=nn.functional.normalize(torch.cross(triangles[:,:,1]-triangles[:,:,0],triangles[:,:,2]-triangles[:,:,0],dim=-1),dim=-1)
        for marker,label in enumerate(self.labels):
            rule=self.anatomical_constraints.get(label,{})
            if not rule:continue
            tolerance=rule.get('surface_tolerance_m',settings.head_surface_tolerance_m)
            good=valid[:,marker]
            if not good.any():continue
            # Nearest physical head surface, not the plane of an arbitrarily
            # distant attachment triangle on another side of the scalp.
            target=observed[good,marker]
            nearest=(centres[good]-target[:,None]).square().sum(dim=-1).argmin(dim=1)
            batch=torch.arange(len(nearest),device=vertices.device)
            surface=centres[good][batch,nearest];normal=normals[good][batch,nearest]
            signed=((observed[good,marker]-surface)*normal).sum(dim=-1)
            terms.append(torch.relu(-tolerance-signed).square().mean()/.01**2)
        return settings.head_surface_weight*torch.stack(terms).mean() if terms else vertices.sum()*0

    def calibrate_attachments(self, values, observations, refs, settings, only_constrained=False):
        from reconstruction.smplx.torch_data import fit_triangle_attachment
        with torch.no_grad():
            output = self(values["latent"], values["root"], values["trans"], values["betas"], values["hand"], values["head"])[3]
            vertices = output.vertices.cpu().numpy()
            rest = (self.body.v_template + torch.einsum("vcn,bn->bvc", self.body.shapedirs,
                    values["betas"]))[0].cpu().numpy()
        faces = self.body.faces_tensor.cpu().numpy()
        counts = []
        for marker, vertex in enumerate(observations.vertex_ids):
            valid = observations.valid[refs, marker]
            if not valid.any():
                counts.append(0)
                continue
            rule = self.anatomical_constraints.get(observations.labels[marker], {})
            if only_constrained and not rule:
                counts.append(0)
                continue
            candidates = self._attachment_candidates(marker, rest, settings.marker_radius_m)
            triangles = vertices[valid][:, faces[candidates]]
            if rule.get("region") == "forehead_midline_hairline":
                from reconstruction.smplx.head_constraints import fit_midline_attachment
                index, weights, _ = fit_midline_attachment(triangles,
                    observations.positions[refs, marker][valid], rest[faces[candidates]],
                    observations.skin_offsets[marker], x=rule.get("midline_x_m", 0.0))
            else:
                index, weights, _ = fit_triangle_attachment(triangles, observations.positions[refs, marker][valid],
                                                           observations.skin_offsets[marker])
            with torch.no_grad():
                self.marker_faces[marker].copy_(torch.as_tensor(faces[candidates[index]], device=self.vertex_ids.device))
                self.marker_barycentric[marker].copy_(torch.as_tensor(weights, device=self.vertex_ids.device))
            counts.append(len(candidates))
        return {"radius_m": settings.marker_radius_m, "candidate_face_counts": counts}

    def head_rotation(self, root, body_rotations):
        from smplx.lbs import batch_rodrigues
        rotation = batch_rodrigues(root)
        for joint in self.head_chain:
            rotation = rotation @ body_rotations[:, joint - 1]
        return rotation

    def forward(self, latent, root, trans, betas, hand_delta, head_delta=None):
        from smplx.lbs import batch_rodrigues

        count = len(latent)
        rotations = self.prior(latent)
        identity = torch.eye(3, device=latent.device, dtype=latent.dtype)
        rotations = torch.where(self.body_free[None, :, None, None], rotations, identity)
        if head_delta is not None and self.head_refinement_active:
            index = torch.tensor([11, 14], device=latent.device)  # full joints 12 (neck), 15 (head)
            correction = batch_rodrigues(head_delta.reshape(-1, 3)).reshape(count, 2, 3, 3)
            rotations = rotations.index_copy(1, index, rotations[:, index] @ correction)
        hand_delta=torch.einsum('bhv,hvc->bhc',hand_delta,self.hand_projection)
        hands = self.hand_mean[None] + hand_delta * self.hand_free
        hand_rotations = batch_rodrigues(hands.reshape(-1, 3)).reshape(count, 2, 15, 3, 3)
        output = self.body(
            betas=betas.expand(count, -1),
            global_orient=batch_rodrigues(root).reshape(count, 1, 3, 3),
            body_pose=rotations,
            left_hand_pose=hand_rotations[:, 0], right_hand_pose=hand_rotations[:, 1],
            transl=trans,
        )
        triangles = output.vertices[:, self.marker_faces]
        markers = (triangles * self.marker_barycentric[None, :, :, None]).sum(dim=2)
        if self.has_offsets:
            normals = torch.cross(triangles[:, :, 1] - triangles[:, :, 0],
                                   triangles[:, :, 2] - triangles[:, :, 0], dim=-1)
            normals = nn.functional.normalize(normals, dim=-1)
            markers = markers + self.skin_offsets[None, :, None] * normals
        return markers, rotations, hands.reshape(count, 90), output


def head_tilt_loss(head_rotation, target_up_in_head, sigma_deg):
    up = head_rotation.new_tensor([0., 1., 0.])  # SMPL-X world up
    predicted = head_rotation.transpose(1, 2) @ up
    return (predicted - target_up_in_head).square().sum(dim=-1).mean() / np.deg2rad(sigma_deg)**2


def _optimize(model, values, observed, valid, times, settings, *, fit_shape, iterations, anchor=None, tilt_targets=None):
    names = ('head',) if settings.head_only else ("latent", "root", "trans", "hand", "head") + (("betas",) if fit_shape and settings.fit_shape else ())
    if settings.head_only:
        for key in ('latent','root','trans','hand','betas'):values[key].requires_grad_(False)
    variables = [values[k] for k in names if (k != "hand" or model.hand_free.any())
                 and (k != "head" or model.head_refinement_active)]
    optimizer = torch.optim.Adam(variables, lr=settings.learning_rate)
    history = []

    def objective():
        prediction, rotations, hands, output = model(values["latent"], values["root"], values["trans"],
                                                values["betas"], values["hand"], values["head"])
        loss = masked_marker_loss(prediction, observed, valid, settings.marker_scale_m)
        if model.anatomical_constraints:
            loss=loss+model.outside_head_loss(output.vertices,observed,valid,settings)
        loss=loss+settings.joint_limit_weight*upper_body_joint_limit_loss(rotations)
        if model.head_glasses is not None:
            rows=values['frame_index']
            supported=model.glass_head_valid[rows]
            if supported.any():
                head=model.head_rotation(values['root'],rotations)[supported]
                target=model.glass_head_rotations[rows][supported]
                weight=model.glass_head_weights[rows][supported]
                def weighted(value):return (value*weight).sum()/weight.sum()
                loss=loss+weighted((head-target).square().sum(dim=(-1,-2)))/(2*np.deg2rad(2.)**2)
                surface=(output.vertices[supported][:,model.glass_bridge_vertices]*model.glass_bridge_weights[None,:,None]).sum(dim=1)
                position=surface+.014*head[:,:,2]
                loss=loss+weighted((position-model.glass_head_positions[rows][supported]).square().sum(dim=-1))/.0075**2
                cad_bridge=target.new_tensor([0.,.0452,.0136])
                glass_origin=model.glass_head_positions[rows][supported]-target@cad_bridge
                eyes=output.joints[supported][:,[23,24]]
                eyes_cad=torch.matmul(eyes-glass_origin[:,None],target)
                # CAD +Z points forward. The nominal lens plane is z=0;
                # target at least 10 mm posterior clearance for the eyeballs.
                loss=loss+200*weighted(torch.relu(eyes_cad[:,:,2]+.010).square().mean(dim=1))/.002**2
                eye_surface=output.vertices[supported][:,model.eyeball_vertex_ids]
                eye_surface_cad=torch.matmul(eye_surface-glass_origin[:,None],target)
                front=eye_surface_cad[:,:,2].amax(dim=1)
                loss=loss+200*weighted(torch.relu(front+.003).square())/.002**2
                midpoint=eyes_cad[:,:,:2].mean(dim=1)
                loss=loss+weighted((midpoint-midpoint.new_tensor([0.,EYE_MIDPOINT_HEIGHT_M])).square().sum(dim=-1))/.008**2
        if tilt_targets is not None:
            loss = loss + settings.imu_tilt_weight * head_tilt_loss(
                model.head_rotation(values["root"], rotations), tilt_targets, settings.imu_tilt_sigma_deg)
        loss = loss + settings.latent_weight * values["latent"].square().mean()
        loss = loss + settings.shape_weight * values["betas"].square().mean()
        loss = loss + settings.hand_weight * (values["hand"] * model.hand_free).square().mean()
        if model.head_refinement_active:
            loss = loss + settings.head_weight * values["head"].square().mean()
        if fit_shape and model.anatomical_constraints:
            loss = loss + model.anatomical_loss(values["betas"])
        if not fit_shape:
            loss = loss + settings.temporal_weight * temporal_loss(rotations, values["trans"], hands, times)
            loss = loss + settings.acceleration_weight * acceleration_loss(rotations,values['trans'],times)
        if anchor is not None:
            length = len(anchor["latent"])
            # Keep overlapping windows coherent without inventing observations.
            loss = loss + 0.1 * sum((values[k][:length] - anchor[k]).square().mean()
                                    for k in ("latent", "root", "trans", "hand", "head"))
        return loss

    best_loss, best_values = float("inf"), None
    for iteration in range(iterations):
        optimizer.zero_grad(set_to_none=True)
        loss = objective()
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite fitting objective; no completed result was saved")
        score = float(loss.detach())
        if score < best_loss:
            best_loss, best_values = score, {k: v.detach().clone() for k, v in values.items()}
        loss.backward()
        if any(v.grad is not None and not torch.isfinite(v.grad).all() for v in variables):
            raise RuntimeError("Nonfinite fitting gradient; no completed result was saved")
        torch.nn.utils.clip_grad_norm_(variables, 100)
        optimizer.step()
        if iteration % 50 == 0 or iteration == iterations - 1:
            history.append({"iteration": iteration, "objective": score})
            print(f"  {'calibration' if fit_shape else 'pose'} {iteration + 1}/{iterations}: {score:.6f}", flush=True)
    with torch.no_grad():
        for key in values:
            values[key].copy_(best_values[key])
    if settings.polish_iterations:
        optimizer = torch.optim.LBFGS(variables, max_iter=settings.polish_iterations,
                                      line_search_fn="strong_wolfe", tolerance_change=1e-8)

        def closure():
            optimizer.zero_grad(set_to_none=True)
            loss = objective()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite LBFGS objective")
            loss.backward()
            return loss

        optimizer.step(closure)
        with torch.no_grad():
            polished = float(objective())
            if not np.isfinite(polished) or polished > best_loss:
                for key in values:
                    values[key].copy_(best_values[key])
            else:
                best_loss = polished
    return {"objective": best_loss, "adam_history": history}


def fit_marker_sequence(model, observations, settings: FitSettings) -> tuple[dict, dict]:
    """Fit shared shape on representative frames, then overlapping pose windows."""
    from scipy.spatial.transform import Rotation

    settings.validate()
    torch.manual_seed(settings.seed)
    device = model.vertex_ids.device
    observed = torch.as_tensor(observations.positions, dtype=torch.float32, device=device)
    valid = torch.as_tensor(observations.valid, dtype=torch.bool, device=device)
    times = torch.as_tensor(observations.times, dtype=torch.float64, device=device)
    count = len(observed)
    tilt_targets = None if model.head_imu is None else torch.as_tensor(
        model.head_imu.up_in_head, dtype=torch.float32, device=device)

    def parameter(value):
        return nn.Parameter(torch.as_tensor(value, dtype=torch.float32, device=device))

    latent = torch.zeros(count, model.prior.latent_size, device=device)
    betas = torch.zeros(1, settings.num_betas, device=device)
    hands = torch.zeros(count, 2, 45, device=device)
    with torch.no_grad():
        template = model(latent[:1], torch.zeros(1, 3, device=device),
                         torch.zeros(1, 3, device=device), betas, hands[:1])[0][0].cpu().numpy()
    root, trans = rigid_initialization(template, observations.positions, observations.valid)
    initial = {"latent": latent, "root": torch.as_tensor(root, dtype=torch.float32, device=device),
               "trans": torch.as_tensor(trans, dtype=torch.float32, device=device), "hand": hands,
               "head": torch.zeros(count, 2, 3, device=device)}
    warm=getattr(model,'warm_start',None)
    if warm is not None:
        def as_tensor(value):return torch.as_tensor(value,dtype=torch.float32,device=device)
        if not np.array_equal(warm['source_sample_rows'],observations.rows):raise ValueError('Warm start source rows differ')
        initial['latent']=as_tensor(warm['vposer_latent'])
        initial['root']=as_tensor(warm['root_orient']);initial['trans']=as_tensor(warm['trans'])
        initial['head']=as_tensor(warm['vposer_head_correction'].reshape(count,2,3))
        initial['hand']=as_tensor(warm['pose_hand'].reshape(count,2,45))-model.hand_mean[None]
        betas=as_tensor(warm['betas'][None])
        with torch.no_grad():
            warm_labels=list(warm['latent_labels'])
            for marker,label in enumerate(model.labels):
                if label in warm_labels and (label not in model.anatomical_constraints or settings.marker_calibration_rounds==0):
                    previous=warm_labels.index(label)
                    model.marker_faces[marker].copy_(torch.as_tensor(warm['marker_faces'][previous],device=device))
                    model.marker_barycentric[marker].copy_(as_tensor(warm['marker_barycentric'][previous]))
    eligible = np.flatnonzero(observations.valid.sum(axis=1) >= 3)
    refs = eligible[np.unique(np.linspace(0, len(eligible) - 1, min(settings.calibration_frames, len(eligible))).astype(int))]
    calibration = {key: parameter(value[refs]) for key, value in initial.items()}
    calibration['frame_index']=torch.as_tensor(refs,dtype=torch.long,device=device)
    calibration["betas"] = parameter(betas).requires_grad_(settings.fit_shape)
    print(f"Calibrating {'shape' if settings.fit_shape else 'neutral-mean pose/markers'} on {len(refs)} frames ({device})", flush=True)
    started = time.monotonic()
    shape_report = _optimize(model, calibration, observed[refs], valid[refs], times[refs], settings,
                              fit_shape=True, iterations=settings.calibration_iterations,
                              tilt_targets=None if tilt_targets is None else tilt_targets[refs])
    attachment_reports = []
    for round_index in range(settings.marker_calibration_rounds):
        print(f"Calibrating surface attachments {round_index + 1}/{settings.marker_calibration_rounds}", flush=True)
        attachment = model.calibrate_attachments(calibration, observations, refs, settings)
        attachment["refinement"] = _optimize(model, calibration, observed[refs], valid[refs], times[refs], settings,
                                               fit_shape=True, iterations=settings.calibration_iterations,
                              tilt_targets=None if tilt_targets is None else tilt_targets[refs])
        attachment_reports.append(attachment)
    if model.anatomical_constraints and not (warm is not None and settings.marker_calibration_rounds==0):
        attachment_reports.append({"final_anatomical_projection": model.calibrate_attachments(
            calibration, observations, refs, settings, only_constrained=True)})
    betas = calibration["betas"].detach()
    # Initialize each source frame from the nearest calibrated pose, while
    # keeping its independently measured root/translation initialization.
    nearest = np.abs(observations.times[:, None] - observations.times[refs][None]).argmin(axis=1)
    for key in ("latent", "hand", "head"):
        if warm is None:initial[key] = calibration[key].detach()[nearest].clone()
        else:initial[key][refs]=calibration[key].detach()
    for key in ("root", "trans"):
        initial[key][refs] = calibration[key].detach()
    reports = []
    step = settings.batch_size - settings.overlap
    for start in range(0, count, step):
        end = min(start + settings.batch_size, count)
        values = {key: parameter(value[start:end]) for key, value in initial.items()}
        values['frame_index']=torch.arange(start,end,device=device)
        values["betas"] = betas
        overlap = min(settings.overlap, end - start) if start else 0
        anchor = {k: initial[k][start:start + overlap].detach().clone() for k in initial} if overlap else None
        print(f"Fitting source rows {observations.rows[start]}..{observations.rows[end - 1]} ({end-start} frames)", flush=True)
        report = _optimize(model, values, observed[start:end], valid[start:end], times[start:end], settings,
                           fit_shape=False, iterations=settings.pose_iterations, anchor=anchor,
                           tilt_targets=None if tilt_targets is None else tilt_targets[start:end])
        reports.append({"start_index": start, "end_index": end, **report})
        with torch.no_grad():
            for key in initial:
                initial[key][start:end] = values[key].detach()
            if getattr(model,'checkpoint_path',None) is not None:
                # This is explicitly partial warm-start state, never a body
                # result. Keep INCOMPLETE until the full sequence is exported.
                hand_delta=torch.einsum('bhv,hvc->bhc',initial['hand'],model.hand_projection)
                np.savez_compressed(model.checkpoint_path,
                    source_sample_rows=observations.rows,latent_labels=np.asarray(model.labels),
                    vposer_latent=initial['latent'].cpu().numpy(),root_orient=initial['root'].cpu().numpy(),
                    trans=initial['trans'].cpu().numpy(),vposer_head_correction=initial['head'].cpu().numpy().reshape(count,6),
                    pose_hand=(model.hand_mean[None]+hand_delta*model.hand_free).cpu().numpy().reshape(count,90),
                    betas=betas.cpu().numpy().reshape(-1),marker_faces=model.marker_faces.cpu().numpy(),
                    marker_barycentric=model.marker_barycentric.cpu().numpy(),
                    checkpoint_completed_through_index=end,checkpoint_is_partial=True)
        if end == count:
            break
    predictions, body_poses, hand_poses, head_rotations = [], [], [], []
    with torch.no_grad():
        for start in range(0, count, settings.batch_size):
            end = min(start + settings.batch_size, count)
            pred, rotation, hand, _ = model(initial["latent"][start:end], initial["root"][start:end],
                initial["trans"][start:end], betas, initial["hand"][start:end], initial["head"][start:end])
            head_rotations.append(model.head_rotation(initial["root"][start:end], rotation).cpu().numpy())
            predictions.append(pred.cpu().numpy())
            body_poses.append(Rotation.from_matrix(rotation.cpu().numpy().reshape(-1, 3, 3)).as_rotvec().reshape(-1, 63))
            hand_poses.append(hand.cpu().numpy())
    predicted = np.concatenate(predictions)
    head_rotations = np.concatenate(head_rotations)
    pose_body, pose_hand = np.concatenate(body_poses), np.concatenate(hand_poses)
    root = initial["root"].detach().cpu().numpy()
    trans = initial["trans"].detach().cpu().numpy()
    result = {
        "trans": trans, "root_orient": root, "pose_body": pose_body,
        "pose_hand": pose_hand, "pose_jaw": np.zeros((count, 3)), "pose_eye": np.zeros((count, 6)),
        "betas": betas.cpu().numpy().reshape(-1), "num_betas": settings.num_betas,
        "poses": np.concatenate((root, pose_body, np.zeros((count, 9)), pose_hand), axis=1),
        "vposer_latent": initial["latent"].detach().cpu().numpy(),
        "vposer_head_correction": initial["head"].detach().cpu().numpy().reshape(count, 6),
        "head_rotation_fit": head_rotations,
        "markers": observations.all_positions, "labels": np.asarray(observations.all_labels),
        "marker_valid": np.isfinite(observations.all_positions).all(axis=-1),
        "latent_labels": np.asarray(observations.labels), "marker_vertex_ids": observations.vertex_ids,
        "marker_skin_offsets_m": observations.skin_offsets, "predicted_markers": predicted,
        "marker_faces": model.marker_faces.cpu().numpy(),
        "marker_barycentric": model.marker_barycentric.cpu().numpy(),
        "fitted_marker_valid": observations.valid, "source_sample_rows": observations.rows,
        "source_frame_numbers": observations.frame_numbers, "source_relative_time_s": observations.times,
        "source_frame_rate": observations.source_rate, "mocap_frame_rate": observations.report["output_frame_rate"],
        "surface_model_type": "smplx", "gender": "neutral", "backend": "pytorch-smplx-vposer",
    }
    if not all(np.isfinite(result[key]).all() for key in ("trans", "poses", "betas", "predicted_markers")):
        raise RuntimeError("Nonfinite fitted parameters; refusing to save a completed result")
    imu_report = {"enabled": False}
    if model.head_imu is not None:
        predicted_up = head_rotations.transpose(0, 2, 1) @ [0., 1., 0.]
        errors = np.rad2deg(np.arccos(np.clip(np.sum(predicted_up * model.head_imu.up_in_head, axis=-1), -1, 1)))
        result.update({"imu_timestamps_ns": model.head_imu.timestamps_ns,
            "imu_up_in_head": model.head_imu.up_in_head,
            "imu_source_left": model.head_imu.source_left, "imu_source_right": model.head_imu.source_right})
        imu_report = {**model.head_imu.report,
            "tilt_error_median_deg": float(np.median(errors)), "tilt_error_p95_deg": float(np.percentile(errors, 95)),
            "tilt_error_per_frame_deg": errors.tolist(),
            "fitted_face_elevation_deg": np.rad2deg(np.arcsin(np.clip(head_rotations[:, 1, 2], -1, 1))).tolist()}
    per_marker = {label: error_statistics(predicted[:, i:i+1], observations.positions[:, i:i+1],
                                         observations.valid[:, i:i+1]) for i, label in enumerate(observations.labels)}
    return result, {
        "settings": asdict(settings), "device": str(device), "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "elapsed_s": time.monotonic() - started, "calibration_source_rows": observations.rows[refs].tolist(),
        "calibration": shape_report, "attachment_calibration": attachment_reports, "pose_windows": reports,
        "marker_error": error_statistics(predicted, observations.positions, observations.valid),
        "per_marker_error": per_marker,
        "finger_optimization_active": [bool(x) for x in model.hand_free.reshape(-1).cpu().tolist()],
        "hand_pose_prior":{'type':'SMPL-X learned hand PCA subspace','components_per_active_hand':settings.hand_pca_components,
            'scope':'Regularized finger estimate from explicitly mapped markers; not independent joint-angle measurement'},
        "lower_body_pose": "fixed identity" if settings.upper_body_only else "VPoser decoded",
        "attachment_policy": "shared triangle barycentric attachments calibrated near explicit layout vertices; fixed skin offsets",
        "anatomical_constraints": model.anatomical_constraints,
        "head_refinement_active": model.head_refinement_active,
        "shape_mode": "fitted neutral model" if settings.fit_shape else "fixed subject shape from warm start" if warm is not None else "fixed neutral mean; all betas zero",
        "head_imu": imu_report,
        "quality_status": "experimental; validate held-out markers, calibration and temporal behavior",
    }
