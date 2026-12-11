"""Automatic evaluation of a generated 2D character animation clip.

Given
  driving/   frames of the motion reference video
  generated/ frames of the generated character animation
  concept    the character concept image
it measures

  pose     - motion fidelity: limb-direction angle error between generated and driving
             poses after subsequence-DTW alignment (bone *directions* are used instead of
             joint positions so that anime body proportions do not count as errors)
  identity - DINOv2 cosine similarity between the character crop in each generated frame
             and the concept image (mean / min / std / drift slope over time)
  face     - anime-face detection rate on generated frames and DINOv2 similarity of the
             detected face to the concept face
  temporal - DINOv2 similarity of consecutive generated frames (flicker / instability)

usage: python evaluate.py --driving DIR --generated DIR --concept IMG --out DIR [--name NAME]
"""
import argparse, glob, json, os
import cv2
import numpy as np
import torch

os.environ.setdefault('HF_HOME', r'D:\thesis_work\hf')
CASCADE = r'D:\thesis_work\models\lbpcascade_animeface.xml'

# COCO-17 body bones used for direction angles (index pairs)
BONES = {
    'L_upper_arm': (5, 7), 'L_forearm': (7, 9), 'R_upper_arm': (6, 8), 'R_forearm': (8, 10),
    'L_thigh': (11, 13), 'L_shin': (13, 15), 'R_thigh': (12, 14), 'R_shin': (14, 16),
    'shoulders': (5, 6), 'torso_L': (5, 11), 'torso_R': (6, 12),
}
KPT_THR = 0.3


def imread(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def load_frames(d, max_h=None):
    fs = sorted(glob.glob(os.path.join(d, '*.png')) + glob.glob(os.path.join(d, '*.jpg')))
    out = []
    for f in fs:
        im = imread(f)
        if max_h and im.shape[0] > max_h:
            s = max_h / im.shape[0]
            im = cv2.resize(im, (int(im.shape[1] * s), max_h), interpolation=cv2.INTER_AREA)
        out.append(im)
    return out


class Models:
    def __init__(self):
        from rtmlib import Wholebody
        from transformers import AutoImageProcessor, AutoModel
        self.wb = Wholebody(mode='performance', backend='onnxruntime', device='cuda')
        self.proc = AutoImageProcessor.from_pretrained('facebook/dinov2-base')
        self.dino = AutoModel.from_pretrained('facebook/dinov2-base', use_safetensors=True).cuda().eval().half()
        self.face = cv2.CascadeClassifier(CASCADE)

    # ---- pose -------------------------------------------------------------
    def pose(self, img):
        """Largest person: (box xyxy, keypoints (133,2), scores (133,)) or None."""
        boxes = self.wb.det_model(img)
        if boxes is None or len(boxes) == 0:
            return None
        areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
        b = np.asarray(boxes[int(np.argmax(areas))], dtype=np.float32)
        kp, sc = self.wb.pose_model(img, bboxes=[b])
        return b, kp[0], sc[0]

    # ---- appearance ---------------------------------------------------------
    @torch.no_grad()
    def embed(self, imgs):
        if not imgs:
            return np.zeros((0, 768), np.float32)
        rgb = [cv2.cvtColor(i, cv2.COLOR_BGR2RGB) for i in imgs]
        out = []
        for k in range(0, len(rgb), 32):
            x = self.proc(images=rgb[k:k + 32], return_tensors='pt')['pixel_values'].cuda().half()
            h = self.dino(pixel_values=x).last_hidden_state
            e = torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1)  # CLS + mean patch
            out.append(torch.nn.functional.normalize(e.float(), dim=1).cpu().numpy())
        return np.concatenate(out)

    def detect_face(self, img):
        g = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        m = max(24, int(min(img.shape[:2]) * 0.06))
        f = self.face.detectMultiScale(g, scaleFactor=1.1, minNeighbors=4, minSize=(m, m))
        if len(f) == 0:
            return None
        x, y, w, h = max(f, key=lambda r: r[2] * r[3])
        return img[y:y + h, x:x + w]


def crop_box(img, box, pad=0.08):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    x0, x1 = max(0, int(x0 - pad * w)), min(img.shape[1], int(x1 + pad * w))
    y0, y1 = max(0, int(y0 - pad * h)), min(img.shape[0], int(y1 + pad * h))
    return img[y0:y1, x0:x1]


def bone_angles(kp, sc):
    """Direction (radians) of each bone, NaN where either joint is not confident."""
    a = np.full(len(BONES), np.nan, np.float32)
    for i, (p, q) in enumerate(BONES.values()):
        if sc[p] > KPT_THR and sc[q] > KPT_THR:
            v = kp[q] - kp[p]
            a[i] = np.arctan2(v[1], v[0])
    return a


def angle_cost(A, B):
    """Pairwise mean absolute bone-direction difference (degrees) between pose sets."""
    d = np.abs(A[:, None, :] - B[None, :, :])
    d = np.minimum(d, 2 * np.pi - d)
    with np.errstate(invalid='ignore'):
        c = np.nanmean(d, axis=2)
    c[np.isnan(c)] = np.pi  # no comparable bones -> worst case
    return np.degrees(c)


def subsequence_dtw(C):
    """Align every row (generated frame) to a contiguous, monotonic run of columns
    (driving frames, which may be tiled to cover loop offsets). Returns path cost list."""
    n, m = C.shape
    D = np.full((n + 1, m + 1), np.inf)
    D[0, :] = 0  # free start anywhere in the driving sequence
    B = np.zeros((n + 1, m + 1), np.int8)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            opts = (D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])
            k = int(np.argmin(opts))
            D[i, j] = C[i - 1, j - 1] + opts[k]
            B[i, j] = k
    j = int(np.argmin(D[n, 1:])) + 1  # free end
    i, path = n, []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        k = B[i, j]
        if k == 0: i, j = i - 1, j - 1
        elif k == 1: i -= 1
        else: j -= 1
    path.reverse()
    per_gen = {}
    for gi, dj in path:
        per_gen.setdefault(gi, []).append(C[gi, dj])
    return np.array([min(per_gen[g]) for g in sorted(per_gen)])


def evaluate(models, driving, generated, concept, max_h=800):
    D = load_frames(driving, max_h)
    G = load_frames(generated, max_h)
    concept_img = imread(concept)
    res = {'n_driving': len(D), 'n_generated': len(G)}

    # pose
    dpose = [models.pose(f) for f in D]
    gpose = [models.pose(f) for f in G]
    res['gen_person_detect_rate'] = float(np.mean([p is not None for p in gpose]))
    dang = np.stack([bone_angles(p[1], p[2]) if p else np.full(len(BONES), np.nan) for p in dpose])
    gang = np.stack([bone_angles(p[1], p[2]) if p else np.full(len(BONES), np.nan) for p in gpose])
    res['gen_valid_bone_ratio'] = float(np.mean(~np.isnan(gang)))
    C = angle_cost(gang, np.concatenate([dang, dang, dang]))  # tile driving for loop offsets
    per_frame_pose = subsequence_dtw(C)
    res['pose_angle_err_mean'] = float(per_frame_pose.mean())
    res['pose_angle_err_median'] = float(np.median(per_frame_pose))
    res['pose_within_20deg'] = float(np.mean(per_frame_pose < 20))

    # identity (person crops vs concept person crop)
    cp = models.pose(concept_img)
    concept_crop = crop_box(concept_img, cp[0]) if cp else concept_img
    gcrops = [crop_box(f, p[0]) if p else f for f, p in zip(G, gpose)]
    e_c = models.embed([concept_crop])[0]
    e_g = models.embed(gcrops)
    sim = e_g @ e_c  # embeddings are L2-normalized -> cosine
    res['identity_sim_mean'] = float(sim.mean())
    res['identity_sim_min'] = float(sim.min())
    res['identity_sim_std'] = float(sim.std())
    t = np.linspace(0, 1, len(sim))
    res['identity_drift_slope'] = float(np.polyfit(t, sim, 1)[0]) if len(sim) > 2 else 0.0

    # temporal stability
    if len(e_g) > 1:
        adj = np.sum(e_g[1:] * e_g[:-1], axis=1)
        res['temporal_adjacent_sim'] = float(adj.mean())
        res['temporal_adjacent_sim_p10'] = float(np.percentile(adj, 10))

    # face
    cface = models.detect_face(concept_crop)
    gfaces = [models.detect_face(c) for c in gcrops]
    res['face_detect_rate'] = float(np.mean([f is not None for f in gfaces]))
    res['concept_face_found'] = cface is not None
    if cface is not None and any(f is not None for f in gfaces):
        e_cf = models.embed([cface])[0]
        e_gf = models.embed([f for f in gfaces if f is not None])
        res['face_sim_mean'] = float((e_gf @ e_cf).mean())

    frames = {'pose_err': per_frame_pose.tolist(), 'identity_sim': sim.tolist(),
              'face_found': [f is not None for f in gfaces]}
    return res, frames, gcrops, concept_crop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--driving', required=True); ap.add_argument('--generated', required=True)
    ap.add_argument('--concept', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--name', default='')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res, frames, _, _ = evaluate(Models(), a.driving, a.generated, a.concept)
    res['name'] = a.name
    json.dump({'summary': res, 'frames': frames}, open(os.path.join(a.out, 'eval.json'), 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()

