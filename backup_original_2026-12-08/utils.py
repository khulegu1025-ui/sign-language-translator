import numpy as np

DATA_DIR = './data'
MODEL_DIR = './model'

CLASSES = [chr(i) for i in range(ord('A'), ord('Z') + 1)] + ['SPACE', 'DEL', 'ENTER']

def extract_features(hand_landmarks) -> list:
    lms = hand_landmarks.landmark

    pts = np.array([[lm.x, lm.y, lm.z] for lm in lms])

    pts_rel = pts - pts[0]

    scale = np.linalg.norm(pts_rel[9]) + 1e-6
    pts_norm = pts_rel / scale

    tip_ids = [4, 8, 12, 16, 20]
    mcp_ids = [2, 5, 9, 13, 17]
    curls = [np.linalg.norm(pts_norm[t] - pts_norm[m]) for t, m in zip(tip_ids, mcp_ids)]

    triplets = [
        (0, 5, 8),
        (0, 9, 12),
        (0, 13, 16),
        (0, 17, 20),
        (0, 2, 4),
    ]
    angles = []
    for a, b, c in triplets:
        v1 = pts_norm[a] - pts_norm[b]
        v2 = pts_norm[c] - pts_norm[b]
        cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
        angles.append(float(np.clip(cos_a, -1, 1)))

    return pts_norm.flatten().tolist() + curls + angles