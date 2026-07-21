import cv2
import numpy as np
import math
import time
import os
import urllib.request
from collections import deque
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core import base_options as bo

# ══════════════════════════════════════════════════════
#  DOWNLOAD MODEL
# ══════════════════════════════════════════════════════
MODEL = "hand_landmarker.task"
if not os.path.exists(MODEL):
    print("Downloading model (~9 MB)...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        MODEL
    )
    print("Done.")

# ══════════════════════════════════════════════════════
#  MEDIAPIPE
# ══════════════════════════════════════════════════════
options = vision.HandLandmarkerOptions(
    base_options=bo.BaseOptions(model_asset_path=MODEL),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)
detector = vision.HandLandmarker.create_from_options(options)

THUMB_TIP  = 4
INDEX_TIP  = 8;  INDEX_PIP  = 6
MIDDLE_TIP = 12; MIDDLE_PIP = 10
RING_TIP   = 16; RING_PIP   = 14
PINKY_TIP  = 20; PINKY_PIP  = 18

CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17)
]

# ══════════════════════════════════════════════════════
#  CAMERA
# ══════════════════════════════════════════════════════
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
W  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
CX = W // 2
CY = H // 2
print(f"Camera: {W}x{H}")

# ══════════════════════════════════════════════════════
#  SCENE
# ══════════════════════════════════════════════════════
scene = []
# each = { name, type, verts4d_base, edges, faces, color, scale, pos, rot }
# faces = list of vertex-index-tuples defining each flat face
#         (front face, back face, and one quad per side)

COLORS = [
    (0,255,0),(0,0,255),(255,50,50),
    (0,255,255),(255,0,255),(255,255,0)
]
cidx       = 0
draw_color = COLORS[cidx]
thickness  = 6
obj_counter = 0

# Tracing state
canvas      = np.zeros((H, W, 3), np.uint8)
live_pts    = []
is_drawing  = False
prev_pt     = None
fist_lock   = False
has_shapes  = False     # once True, screen goes black (camera hidden)

move_ref_hand  = None
scale_ref_dist = None
scale_ref_size = None

left_angle_hist = deque(maxlen=6)
view_rx = view_ry = view_rz = 0.0

# ══════════════════════════════════════════════════════
#  LANDMARK HELPERS
# ══════════════════════════════════════════════════════
def lm_px(lm, idx):
    return (int(lm[idx].x * W), int(lm[idx].y * H))

def finger_up(lm, tip, pip):
    return lm[tip].y < lm[pip].y

def only_index(lm):
    return (    finger_up(lm, INDEX_TIP,  INDEX_PIP)  and
            not finger_up(lm, MIDDLE_TIP, MIDDLE_PIP) and
            not finger_up(lm, RING_TIP,   RING_PIP)   and
            not finger_up(lm, PINKY_TIP,  PINKY_PIP))

def all_open(lm):
    return (finger_up(lm, INDEX_TIP,  INDEX_PIP)  and
            finger_up(lm, MIDDLE_TIP, MIDDLE_PIP) and
            finger_up(lm, RING_TIP,   RING_PIP)   and
            finger_up(lm, PINKY_TIP,  PINKY_PIP))

def is_fist(lm):
    return (not finger_up(lm, INDEX_TIP,  INDEX_PIP)  and
            not finger_up(lm, MIDDLE_TIP, MIDDLE_PIP) and
            not finger_up(lm, RING_TIP,   RING_PIP)   and
            not finger_up(lm, PINKY_TIP,  PINKY_PIP))

def thumbs_up(lm):
    thumb_extended = lm[4].y < lm[3].y < lm[2].y
    others_closed = (
        not finger_up(lm, INDEX_TIP,  INDEX_PIP)  and
        not finger_up(lm, MIDDLE_TIP, MIDDLE_PIP) and
        not finger_up(lm, RING_TIP,   RING_PIP)   and
        not finger_up(lm, PINKY_TIP,  PINKY_PIP)
    )
    return thumb_extended and others_closed

def is_pinching(lm, threshold=55):
    tx, ty = lm_px(lm, THUMB_TIP)
    ix, iy = lm_px(lm, INDEX_TIP)
    dist = math.hypot(ix-tx, iy-ty)
    middle_curled = not finger_up(lm, MIDDLE_TIP, MIDDLE_PIP)
    return dist < threshold and middle_curled

def pinch_dist(lm):
    tx, ty = lm_px(lm, THUMB_TIP)
    ix, iy = lm_px(lm, INDEX_TIP)
    return math.hypot(ix-tx, iy-ty)

def draw_skeleton(frame, lm, col):
    """Draws ONLY the hand skeleton — no camera pixels involved."""
    for a, b in CONNECTIONS:
        cv2.line(frame, lm_px(lm,a), lm_px(lm,b), col, 3)
    for i in range(21):
        cv2.circle(frame, lm_px(lm,i), 6, (255,255,255), -1)
        cv2.circle(frame, lm_px(lm,i), 6, col, 2)

# ══════════════════════════════════════════════════════
#  TRACE -> BLOB -> EDGES -> POLYGON -> EXTRUDE
# ══════════════════════════════════════════════════════
def trace_to_blob(pts, mask_shape):
    mask = np.zeros(mask_shape, np.uint8)
    if len(pts) < 3:
        return mask
    pts_arr = np.array(pts, dtype=np.int32)
    for i in range(1, len(pts_arr)):
        cv2.line(mask, tuple(pts_arr[i-1]), tuple(pts_arr[i]), 255, 8)
    cv2.line(mask, tuple(pts_arr[-1]), tuple(pts_arr[0]), 255, 8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15,15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    fill = mask.copy()
    h, w = mask.shape
    ff_mask = np.zeros((h+2, w+2), np.uint8)
    cxp = int(np.mean(pts_arr[:,0]))
    cyp = int(np.mean(pts_arr[:,1]))
    if 0 <= cxp < w and 0 <= cyp < h:
        cv2.floodFill(fill, ff_mask, (cxp, cyp), 255)
    return cv2.bitwise_or(mask, fill)

def blob_to_edges(blob_mask):
    smoothed = cv2.GaussianBlur(blob_mask, (5,5), 0)
    edges = cv2.Canny(smoothed, 50, 150)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
    edges = cv2.dilate(edges, k, iterations=1)
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL,
                                cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        cnts, _ = cv2.findContours(blob_mask, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
    biggest = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(biggest) < 1500:
        return None
    return biggest

def contour_to_polygon(cnt, epsilon_ratio=0.02):
    peri = cv2.arcLength(cnt, True)
    epsilon = epsilon_ratio * peri
    approx = cv2.approxPolyDP(cnt, epsilon, True)
    return [tuple(p[0]) for p in approx]

def classify_shape(pts):
    n = len(pts)
    if n == 3: return "TRIANGLE"
    elif n == 4:
        arr = np.array(pts, dtype=float)
        sides = [np.linalg.norm(arr[(i+1)%4]-arr[i]) for i in range(4)]
        ratio = max(sides)/(min(sides)+0.001)
        return "SQUARE" if ratio < 1.3 else "RECTANGLE"
    elif n == 5: return "PENTAGON"
    elif n == 6: return "HEXAGON"
    elif n >= 8: return "CIRCLE"
    return "POLYGON"

def extrude_to_local_3d(corners_2d, depth=130):
    """
    Builds extruded prism AND its face list for solid fill rendering.

    Returns:
        verts  : (2n, 4) array  [front verts..., back verts...]
        edges  : list of (i,j) wireframe edges
        faces  : list of vertex-index lists, one per flat face
                 face 0       = front face (n verts)
                 face 1       = back face  (n verts)
                 faces 2..n+1 = side quads (4 verts each)
        shape_name, spawn_pos
    """
    shape_name = classify_shape(corners_2d)
    n = len(corners_2d)
    cx_shape = np.mean([p[0] for p in corners_2d])
    cy_shape = np.mean([p[1] for p in corners_2d])

    front, back = [], []
    for (px, py) in corners_2d:
        lx = px - cx_shape
        ly = py - cy_shape
        front.append([lx, ly, -depth/2, 1.0])
        back.append( [lx, ly,  depth/2, 1.0])
    verts = np.array(front + back, dtype=float)

    edges = []
    for i in range(n): edges.append((i, (i+1) % n))
    for i in range(n): edges.append((n+i, n + (i+1) % n))
    for i in range(n): edges.append((i, n+i))

    # ── FACES for solid filling ──────────────────────
    faces = []
    faces.append(list(range(n)))                          # front face
    faces.append(list(range(n, 2*n))[::-1])                # back face (reversed winding)
    for i in range(n):                                      # side quads
        a = i
        b = (i+1) % n
        faces.append([a, b, n+b, n+a])

    spawn_pos = [cx_shape - CX, cy_shape - CY, 0.0]
    return verts, edges, faces, shape_name, spawn_pos

# ══════════════════════════════════════════════════════
#  4D TRANSFORM
# ══════════════════════════════════════════════════════
def make_4x4_rot(rx_deg, ry_deg, rz_deg):
    rx = math.radians(rx_deg); ry = math.radians(ry_deg); rz = math.radians(rz_deg)
    cx,sx = math.cos(rx), math.sin(rx)
    Rx = np.array([[1,0,0,0],[0,cx,-sx,0],[0,sx,cx,0],[0,0,0,1]], dtype=float)
    cy,sy = math.cos(ry), math.sin(ry)
    Ry = np.array([[cy,0,sy,0],[0,1,0,0],[-sy,0,cy,0],[0,0,0,1]], dtype=float)
    cz,sz = math.cos(rz), math.sin(rz)
    Rz = np.array([[cz,-sz,0,0],[sz,cz,0,0],[0,0,1,0],[0,0,0,1]], dtype=float)
    return Rx @ Ry @ Rz

def project_4d(pts4d, f=600):
    out = []
    for x,y,z,w in pts4d:
        zp = z + f
        if abs(zp) < 0.001: zp = 0.001
        out.append((int(CX + f*x/zp), int(CY + f*y/zp)))
    return out

def get_world_verts(obj):
    v = obj["verts4d_base"].copy()
    v[:, :3] *= obj["scale"]
    R = make_4x4_rot(*obj["rot"])
    v = v @ R.T
    v[:, 0] += obj["pos"][0]
    v[:, 1] += obj["pos"][1]
    v[:, 2] += obj["pos"][2]
    return v

def get_object_screen_center(obj):
    world  = get_world_verts(obj)
    viewed = world @ make_4x4_rot(view_rx, view_ry, view_rz).T
    proj   = project_4d(viewed)
    xs = [p[0] for p in proj]; ys = [p[1] for p in proj]
    return (int(np.mean(xs)), int(np.mean(ys)))

def nearest_object_to(px, py):
    if not scene:
        return None
    dists = []
    for obj in scene:
        c = get_object_screen_center(obj)
        dists.append(math.hypot(px-c[0], py-c[1]))
    return int(np.argmin(dists))

# ══════════════════════════════════════════════════════
#  SOLID FILL RENDERING — painter's algorithm
# ══════════════════════════════════════════════════════
def render_scene_solid(frame, target_idx):
    """
    Renders all objects as SOLID FILLED shapes.

    Technique:
    1. Transform all faces of all objects into view space
    2. Compute average depth (Z) of each face
    3. Sort ALL faces (across all objects) back-to-front
    4. Fill each face with cv2.fillPoly, darkest = farthest
    5. Draw a thin edge outline on top for definition
    """
    Rview = make_4x4_rot(view_rx, view_ry, view_rz)

    # Collect (avg_z, polygon_points, color, is_target) for every face
    draw_list = []

    for idx, obj in enumerate(scene):
        world  = get_world_verts(obj)
        viewed = world @ Rview.T
        proj   = project_4d(viewed)
        is_target = (idx == target_idx)

        for face in obj["faces"]:
            zs = [viewed[v][2] for v in face]
            avg_z = sum(zs) / len(zs)
            pts2d = [proj[v] for v in face]
            draw_list.append((avg_z, pts2d, obj["color"], is_target, obj["name"]))

    # Sort: farthest (largest z, since z+f increases away from camera... 
    # here larger Z = farther because of our projection convention)
    draw_list.sort(key=lambda d: d[0], reverse=True)

    name_positions = {}

    for avg_z, pts2d, color, is_target, name in draw_list:
        # Depth-based shading: farther = darker
        bright = max(0.35, min(1.0, (avg_z*-1 + 300) / 600))
        shaded = tuple(int(c * bright) for c in color)

        pts_arr = np.array(pts2d, dtype=np.int32)

        # FILLED polygon — this is the key change (solid, not wireframe)
        cv2.fillPoly(frame, [pts_arr], shaded)

        # Thin outline on top for shape definition
        edge_col = (0,255,255) if is_target else tuple(int(c*0.6) for c in color)
        cv2.polylines(frame, [pts_arr], True, edge_col,
                      3 if is_target else 1, cv2.LINE_AA)

        # Track centroid for label (use the largest/frontmost face)
        cx_f = int(np.mean([p[0] for p in pts2d]))
        cy_f = int(np.mean([p[1] for p in pts2d]))
        name_positions[name] = (cx_f, cy_f)

    # Draw labels last so they're always on top
    for name, (cx_f, cy_f) in name_positions.items():
        cv2.putText(frame, name, (cx_f-30, cy_f),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255,255,255), 1)

# ══════════════════════════════════════════════════════
#  LEGEND
# ══════════════════════════════════════════════════════
LEGEND = [
    ("Index only",      "Trace shape"),
    ("Fist",            "Close + extrude to 3D"),
    ("Open hand",        "Clear everything"),
    ("Pinch (R hand)",  "Resize nearest object"),
    ("Thumbs up + move","Move nearest object"),
    ("Left hand move",  "Rotate scene"),
]

def draw_legend(frame):
    panel_w = 360
    panel_h = 30 + len(LEGEND)*22
    x0, y0 = W - panel_w - 10, H - panel_h - 10
    ov = frame.copy()
    cv2.rectangle(ov, (x0,y0), (x0+panel_w, y0+panel_h), (15,15,15), -1)
    cv2.addWeighted(ov, 0.75, frame, 0.25, 0, frame)
    cv2.rectangle(frame, (x0,y0), (x0+panel_w, y0+panel_h), (0,200,255), 1)
    cv2.putText(frame, "GESTURE GUIDE", (x0+12, y0+20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0,220,255), 1)
    for i, (g, a) in enumerate(LEGEND):
        y = y0 + 40 + i*22
        cv2.putText(frame, g, (x0+12, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255,255,255), 1)
        cv2.putText(frame, a, (x0+175, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, (150,220,255), 1)

def draw_hud(frame, gesture):
    ov = frame.copy()
    cv2.rectangle(ov,(0,0),(W,55),(10,10,10),-1)
    cv2.addWeighted(ov,0.55,frame,0.45,0,frame)
    cv2.putText(frame, gesture,(14,36),
                cv2.FONT_HERSHEY_SIMPLEX,0.68,(0,255,180),2)
    info = f"Objects: {len(scene)}"
    cv2.putText(frame, info, (W-150, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180,180,180), 1)

# ══════════════════════════════════════════════════════
#  WARM UP
# ══════════════════════════════════════════════════════
print("Warming up camera...")
t0 = time.time()
while time.time()-t0 < 2:
    cap.read()

print("\nReady!")
print("="*55)
for g, a in LEGEND:
    print(f"  {g:<20} -> {a}")
print("="*55)
print("Screen stays normal during tracing.")
print("Once your first shape is extruded (FIST), background goes BLACK")
print("— only hand skeletons and solid 3D shapes will be visible.")
print("Keys: Q=quit  C=colour  Z=undo  X=delete nearest  R=clear all")

# ══════════════════════════════════════════════════════
#  MAIN LOOP
# ══════════════════════════════════════════════════════
frame_ts = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame  = cv2.flip(frame, 1)
    rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    frame_ts += 33
    result = detector.detect_for_video(mp_img, frame_ts)

    right_lm = left_lm = None
    gesture  = "Show your hands..."

    if result.hand_landmarks:
        for lm, hd in zip(result.hand_landmarks, result.handedness):
            label = hd[0].category_name
            if label == "Right":
                right_lm = lm
            else:
                left_lm = lm

    # ══════════════════════════════════════════════════
    #  PREPARE BASE CANVAS
    #  - Before first shape: show camera (for tracing reference)
    #  - After first shape:  pure black, hands+shapes only
    # ══════════════════════════════════════════════════
    if has_shapes:
        out = np.zeros((H, W, 3), np.uint8)   # pure black, no camera, no body
    else:
        out = frame.copy()                     # show camera while tracing first shape

    # ══════════════════════════════════════════════════
    #  RIGHT HAND
    # ══════════════════════════════════════════════════
    if right_lm is not None:
        tip_px = lm_px(right_lm, INDEX_TIP)
        tx, ty = tip_px

        if is_pinching(right_lm):
            target = nearest_object_to(tx, ty)
            if target is not None:
                dist = pinch_dist(right_lm)
                if scale_ref_dist is None:
                    scale_ref_dist = dist
                    scale_ref_size = scene[target]["scale"]
                ratio = dist / max(scale_ref_dist, 1)
                new_scale = max(0.2, min(4.0, scale_ref_size * (1 + (ratio-1)*1.5)))
                scene[target]["scale"] = new_scale
                gesture = f"PINCH -> resizing {scene[target]['name']} ({new_scale:.2f}x)"
            else:
                gesture = "Pinching — no object nearby"
            move_ref_hand = None

        elif thumbs_up(right_lm):
            wrist = lm_px(right_lm, 0)
            target = nearest_object_to(wrist[0], wrist[1])
            if target is not None:
                if move_ref_hand is not None:
                    dx = wrist[0] - move_ref_hand[0]
                    dy = wrist[1] - move_ref_hand[1]
                    scene[target]["pos"][0] += dx
                    scene[target]["pos"][1] += dy
                move_ref_hand = wrist
                gesture = f"THUMBS UP -> moving {scene[target]['name']}"
            else:
                gesture = "Thumbs up — no object nearby"
            scale_ref_dist = None

        elif all_open(right_lm):
            gesture = "OPEN HAND -> CLEAR ALL"
            canvas[:] = 0
            live_pts.clear()
            scene.clear()
            is_drawing = False
            prev_pt = None
            move_ref_hand = None
            scale_ref_dist = None
            has_shapes = False   # back to camera view

        elif only_index(right_lm):
            gesture = f"TRACING @ ({tx},{ty})"
            is_drawing = True
            if prev_pt is not None:
                cv2.line(canvas, prev_pt, tip_px, draw_color, thickness)
            live_pts.append(tip_px)
            prev_pt = tip_px
            fist_lock = False
            move_ref_hand = None
            scale_ref_dist = None

        elif is_fist(right_lm):
            if not fist_lock and len(live_pts) >= 3:
                fist_lock = True
                blob = trace_to_blob(live_pts, (H, W))
                cnt  = blob_to_edges(blob)
                if cnt is not None:
                    corners = contour_to_polygon(cnt, 0.02)
                    if len(corners) >= 3:
                        verts4d, edges, faces, shape_name, spawn_pos = \
                            extrude_to_local_3d(corners, depth=130)
                        obj_counter += 1
                        scene.append({
                            "name":  f"{shape_name.title()}_{obj_counter}",
                            "type":  shape_name,
                            "verts4d_base": verts4d,
                            "edges": edges,
                            "faces": faces,
                            "color": draw_color,
                            "scale": 1.0,
                            "pos":   spawn_pos,
                            "rot":   [0.0, 0.0, 0.0],
                        })
                        print(f"Created {scene[-1]['name']} (solid)")
                        canvas[:] = 0
                        live_pts.clear()
                        cidx = (cidx+1) % len(COLORS)
                        draw_color = COLORS[cidx]
                        has_shapes = True   # ★ switch to black background ★
            gesture = "FIST -> shape extruded to 3D"
            is_drawing = False
            prev_pt = None
            move_ref_hand = None
            scale_ref_dist = None

        else:
            fist_lock = False
            is_drawing = False
            prev_pt = None
            move_ref_hand = None
            scale_ref_dist = None

    else:
        is_drawing = False
        prev_pt = None
        move_ref_hand = None
        scale_ref_dist = None

    # ══════════════════════════════════════════════════
    #  LEFT HAND — rotate scene
    # ══════════════════════════════════════════════════
    if left_lm is not None:
        wx = int(left_lm[0].x * W)
        wy = int(left_lm[0].y * H)
        angle = math.degrees(math.atan2(wy-CY, wx-CX))
        left_angle_hist.append(angle)
        if len(left_angle_hist) >= 2:
            a1, a2 = left_angle_hist[-2], left_angle_hist[-1]
            delta = a2 - a1
            if delta > 180: delta -= 360
            if delta < -180: delta += 360
            view_ry += delta * 1.2
    else:
        left_angle_hist.clear()

    # ══════════════════════════════════════════════════
    #  COMPOSE — tracing overlay (only before extrusion)
    # ══════════════════════════════════════════════════
    if not has_shapes:
        mask = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
        out[mask > 0] = canvas[mask > 0]

    # ── Render solid 3D objects ────────────────────────
    nearest_target = None
    if right_lm is not None:
        tip = lm_px(right_lm, INDEX_TIP)
        nearest_target = nearest_object_to(tip[0], tip[1])

    render_scene_solid(out, nearest_target)

    # ── Draw hand skeletons LAST so they're on top ─────
    if right_lm is not None:
        draw_skeleton(out, right_lm, (0,220,100))
    if left_lm is not None:
        draw_skeleton(out, left_lm, (255,120,60))
        cv2.circle(out, lm_px(left_lm,0), 10, (0,180,255), -1)

    if right_lm is not None and (is_pinching(right_lm)):
        tx2,ty2 = lm_px(right_lm, THUMB_TIP)
        ix2,iy2 = lm_px(right_lm, INDEX_TIP)
        cv2.line(out,(tx2,ty2),(ix2,iy2),(255,140,0),3)

    draw_hud(out, gesture)
    draw_legend(out)

    cv2.imshow("Gesture 3D — Solid Shapes", out)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        cidx       = (cidx+1) % len(COLORS)
        draw_color = COLORS[cidx]
    elif key in (ord('+'), ord('=')):
        thickness = min(thickness+2, 50)
    elif key == ord('-'):
        thickness = max(thickness-2, 2)
    elif key == ord('z'):
        if scene:
            removed = scene.pop()
            print(f"Undo: removed {removed['name']}")
            if not scene:
                has_shapes = False
    elif key == ord('x'):
        if scene and right_lm is not None:
            tip = lm_px(right_lm, INDEX_TIP)
            idx = nearest_object_to(tip[0], tip[1])
            if idx is not None:
                removed = scene.pop(idx)
                print(f"Deleted {removed['name']}")
                if not scene:
                    has_shapes = False
    elif key == ord('r'):
        scene.clear()
        canvas[:] = 0
        live_pts.clear()
        view_rx = view_ry = view_rz = 0.0
        has_shapes = False
        print("Cleared everything — back to camera view.")

cap.release()
detector.close()
cv2.destroyAllWindows()

print("\n=== FINAL SCENE ===")
for obj in scene:
    print(f"{obj['name']}: scale={obj['scale']:.2f} pos={[round(p,1) for p in obj['pos']]}")