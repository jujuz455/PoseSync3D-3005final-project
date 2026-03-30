import os, json, sqlite3, base64, threading
import numpy as np

from flask import (Flask, render_template, request,
                   jsonify, redirect, url_for, Response)
from flask_socketio import SocketIO, emit, join_room

# ============================================================
# 1. Optional AI Imports
# ============================================================
AI_AVAILABLE    = False
yolo_model      = None
pose_landmarker = None
POSE_MODEL      = 'pose_landmarker_lite.task'

try:
    import cv2
    import mediapipe as mp
    from ultralytics import YOLO

    if not os.path.exists(POSE_MODEL):
        raise FileNotFoundError(f"'{POSE_MODEL}' not found")

    print("Loading AI models...")
    yolo_model = YOLO('yolov8n.pt')

    _BaseOptions = mp.tasks.BaseOptions
    _PLandmarker = mp.tasks.vision.PoseLandmarker
    _PLOptions   = mp.tasks.vision.PoseLandmarkerOptions
    _RunningMode = mp.tasks.vision.RunningMode

    pose_landmarker = _PLandmarker.create_from_options(_PLOptions(
        base_options=_BaseOptions(model_asset_path=POSE_MODEL),
        running_mode=_RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    ))
    AI_AVAILABLE = True
    print("✅ AI ready (YOLO + MediaPipe Tasks API)")

except Exception as e:
    print(f"⚠️  AI not available: {e}")

# ============================================================
# 2. Flask + SocketIO
#    async_mode='threading' works without eventlet/gevent
# ============================================================
app = Flask(__name__)
app.config['SECRET_KEY'] = 'posesync-dev-secret'
socketio = SocketIO(app, async_mode='threading', cors_allowed_origins='*')

UPLOAD_FOLDER   = 'static/uploads'
DB_FILE         = 'posesync.db'
VRM_STATIC_PATH = 'uploads/miku.vrm'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ============================================================
# 3. Database
# ============================================================
def get_db():
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn

def init_db():
    if not os.path.exists(DB_FILE):
        conn = get_db()
        with open('schema.sql') as f:
            conn.executescript(f.read())
        conn.commit(); conn.close()
        print("✅ DB initialised")

def upgrade_db():
    conn = get_db()
    for col in ['pose_data_json TEXT']:
        try:
            conn.execute(f'ALTER TABLE dance_videos ADD COLUMN {col}')
            conn.commit()
        except sqlite3.OperationalError:
            pass
    conn.close()

# ============================================================
# 4. Dashboard
# ============================================================
@app.route('/')
def index():
    conn          = get_db()
    search        = request.args.get('search', '')
    status_filter = request.args.get('status', 'All')

    sql    = '''
        SELECT rt.task_id, v.title AS video_title, a.avatar_name,
               rt.status, rt.progress_percent, a.avatar_id
        FROM render_tasks rt
        JOIN dance_videos v ON rt.video_id  = v.video_id
        JOIN ai_avatars   a ON rt.avatar_id = a.avatar_id
        WHERE 1=1
    '''
    params = []
    if search:
        sql += ' AND v.title LIKE ?'; params.append('%' + search + '%')
    if status_filter != 'All':
        sql += ' AND rt.status = ?'; params.append(status_filter)
    sql += ' ORDER BY rt.task_id DESC'

    tasks   = conn.execute(sql, params).fetchall()
    avatars = conn.execute('SELECT avatar_id, avatar_name, rigging_type FROM ai_avatars').fetchall()
    videos  = conn.execute('SELECT video_id, title FROM dance_videos ORDER BY title').fetchall()
    stats   = conn.execute('''SELECT COUNT(*) total,
        SUM(status="Completed") completed,
        SUM(status="Processing") processing,
        SUM(status="Pending") pending
        FROM render_tasks''').fetchone()
    conn.close()
    return render_template('index.html', tasks=tasks, avatars=avatars, videos=videos,
                           current_search=search, current_status=status_filter, stats=stats)

# ============================================================
# 5. Render Task CRUD
# ============================================================
@app.route('/assign_task', methods=['POST'])
def assign_task():
    conn = get_db()
    conn.execute("INSERT INTO render_tasks (video_id,avatar_id,status,progress_percent) VALUES(?,?,'Pending',0)",
                 (request.form['video_id'], request.form['avatar_id']))
    conn.commit(); conn.close()
    return redirect(url_for('index'))

@app.route('/update_task/<int:task_id>', methods=['POST'])
def update_task(task_id):
    s = request.form['status']
    p = 100 if s == 'Completed' else (50 if s == 'Processing' else 0)
    conn = get_db()
    conn.execute('UPDATE render_tasks SET status=?,progress_percent=? WHERE task_id=?', (s, p, task_id))
    conn.commit(); conn.close()
    return redirect(url_for('index'))

@app.route('/delete_task/<int:task_id>', methods=['POST'])
def delete_task(task_id):
    conn = get_db()
    conn.execute('DELETE FROM render_tasks WHERE task_id=?', (task_id,))
    conn.commit(); conn.close()
    return redirect(url_for('index'))

# ============================================================
# 6. Avatar Detail
# ============================================================
@app.route('/avatar/<int:avatar_id>')
def avatar_detail(avatar_id):
    conn   = get_db()
    avatar = conn.execute('SELECT * FROM ai_avatars WHERE avatar_id=?', (avatar_id,)).fetchone()
    videos = conn.execute('''
        SELECT v.title, rt.status, rt.progress_percent, rt.task_id
        FROM render_tasks rt JOIN dance_videos v ON rt.video_id=v.video_id
        WHERE rt.avatar_id=? ORDER BY rt.status DESC
    ''', (avatar_id,)).fetchall()
    conn.close()
    return render_template('avatar_detail.html', avatar=avatar, rendered_videos=videos)

# ============================================================
# 7. Video Library
# ============================================================
@app.route('/videos')
def videos():
    conn = get_db()
    vids = conn.execute('''
        SELECT dv.video_id, dv.title, dv.fps, dv.codec, u.username,
               GROUP_CONCAT(ms.style_name, ', ') style_names,
               CASE WHEN dv.pose_data_json IS NOT NULL THEN 1 ELSE 0 END has_pose
        FROM dance_videos dv
        LEFT JOIN users u              ON dv.uploader_id=u.user_id
        LEFT JOIN video_style_tags vst ON dv.video_id=vst.video_id
        LEFT JOIN motion_styles ms     ON vst.style_id=ms.style_id
        GROUP BY dv.video_id ORDER BY dv.video_id DESC
    ''').fetchall()
    styles = conn.execute('SELECT style_id, style_name FROM motion_styles ORDER BY style_name').fetchall()
    users  = conn.execute('SELECT user_id, username FROM users ORDER BY username').fetchall()
    conn.close()
    return render_template('videos.html', videos=vids, all_styles=styles, users=users)

@app.route('/add_video', methods=['POST'])
def add_video():
    conn = get_db()
    conn.execute('INSERT INTO dance_videos (title,fps,codec,uploader_id) VALUES(?,?,?,?)',
                 (request.form['title'], request.form.get('fps',30),
                  request.form.get('codec','H.264'), request.form.get('uploader_id',1)))
    conn.commit(); conn.close()
    return redirect(url_for('videos'))

@app.route('/delete_video/<int:video_id>', methods=['POST'])
def delete_video(video_id):
    conn = get_db()
    conn.execute('DELETE FROM dance_videos WHERE video_id=?', (video_id,))
    conn.commit(); conn.close()
    return redirect(url_for('videos'))

@app.route('/add_style_tag', methods=['POST'])
def add_style_tag():
    conn = get_db()
    conn.execute('INSERT OR IGNORE INTO video_style_tags (video_id,style_id) VALUES(?,?)',
                 (request.form['video_id'], request.form['style_id']))
    conn.commit(); conn.close()
    return redirect(url_for('videos'))

# ============================================================
# 8. Upload Page (legacy single-request mode)
# ============================================================
@app.route('/upload_page')
def upload_page():
    return render_template('upload.html', ai_available=AI_AVAILABLE)

@app.route('/upload', methods=['POST'])
def upload_video():
    if not AI_AVAILABLE:
        return jsonify({'error': 'AI not available'}), 503
    if 'video' not in request.files:
        return jsonify({'error': 'No video'}), 400
    f    = request.files['video']
    path = os.path.join(UPLOAD_FOLDER, f.filename)
    f.save(path)
    try:
        data = _process_video_file(path)
        _save_video_to_db(f.filename, data)
        return jsonify({
            'video_id':         data['video_id'],
            'fps':              data['original_fps'],
            'stored_fps':       data['stored_fps'],
            'total_frames':     len(data['frames']),
            'frames_with_pose': sum(1 for fr in data['frames'] if fr['joints']),
        })
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({'error': str(e)}), 500

# ============================================================
# 9. VRM Viewer (pre-recorded)
# ============================================================
@app.route('/viewer/<int:video_id>')
def vrm_viewer(video_id):
    conn = get_db()
    row  = conn.execute(
        'SELECT title, fps, pose_data_json FROM dance_videos WHERE video_id=?', (video_id,)
    ).fetchone()
    conn.close()
    if not row:
        return 'Video not found', 404
    vrm_url   = url_for('static', filename=VRM_STATIC_PATH)
    pose_json = row['pose_data_json'] or json.dumps(
        {'fps': 15, 'width': 1280, 'height': 720, 'frames': []})
    return render_template('vrm_viewer.html',
                           video_id=video_id,
                           video_title=row['title'],
                           vrm_url=vrm_url,
                           pose_data_json=pose_json)

# ============================================================
# 10. BVH Export  ← NEW
# ============================================================
@app.route('/export_bvh/<int:video_id>')
def export_bvh(video_id):
    from bvh_utils import pose_json_to_bvh
    conn = get_db()
    row  = conn.execute(
        'SELECT title, pose_data_json FROM dance_videos WHERE video_id=?', (video_id,)
    ).fetchone()
    conn.close()
    if not row or not row['pose_data_json']:
        return 'No pose data for this video. Upload through AI Extractor first.', 404
    try:
        pose_data = json.loads(row['pose_data_json'])
        bvh_bytes = pose_json_to_bvh(pose_data, row['title'])
        safe_name = ''.join(c if c.isalnum() or c in '-_' else '_' for c in row['title'])
        return Response(
            bvh_bytes,
            mimetype='application/octet-stream',
            headers={'Content-Disposition': f'attachment; filename="{safe_name}.bvh"'}
        )
    except Exception as e:
        return f'BVH export failed: {e}', 500

# ============================================================
# 11. Live Mode page  ← NEW
# ============================================================
@app.route('/live')
def live_viewer():
    vrm_url = url_for('static', filename=VRM_STATIC_PATH)
    return render_template('live_viewer.html',
                           ai_available=AI_AVAILABLE,
                           vrm_url=vrm_url)

# ============================================================
# 12. SocketIO — Streaming Upload  ← NEW
#
#  Architecture:
#    Browser  →  [SocketIO/WebSocket]  →  Server (YOLO + MediaPipe)
#    Server   →  [SocketIO/WebSocket]  →  Browser (pose JSON per frame)
#
#  In a production WebRTC deployment the browser would send the camera
#  MediaStream via an RTCPeerConnection (RTP/SRTP transport), and pose
#  data would return over an RTCDataChannel (SCTP/DTLS).  Here we use
#  SocketIO (WebSocket) which carries the same data with simpler setup
#  and no STUN/TURN infrastructure.
# ============================================================

@socketio.on('connect')
def on_connect():
    emit('server_ready', {'ai': AI_AVAILABLE})

# ── Streaming upload: client sends video file in chunks ──────────

@socketio.on('stream_upload_start')
def stream_upload_start(data):
    """Client announces a new streaming upload."""
    sid = request.sid
    join_room(sid)
    filename = data.get('filename', 'upload.mp4')
    path     = os.path.join(UPLOAD_FOLDER, f'stream_{sid[:8]}_{filename}')
    # Store state in server-side dict keyed by sid
    _upload_state[sid] = {'path': path, 'buf': open(path, 'wb'), 'filename': filename}
    emit('stream_upload_ready', {'path': path})

_upload_state = {}   # sid → {path, buf, filename}

@socketio.on('stream_upload_chunk')
def stream_upload_chunk(data):
    sid   = request.sid
    state = _upload_state.get(sid)
    if not state: return
    chunk = base64.b64decode(data['chunk'])
    state['buf'].write(chunk)

@socketio.on('stream_upload_done')
def stream_upload_done(_):
    """All chunks received — start processing in background thread."""
    sid   = request.sid
    state = _upload_state.get(sid)
    if not state: return
    state['buf'].close()

    if not AI_AVAILABLE:
        emit('stream_error', {'msg': 'AI not available on this server'})
        _upload_state.pop(sid, None)
        return

    # Run processing in background so SocketIO stays responsive
    def process():
        try:
            path     = state['path']
            filename = state['filename']
            emit('stream_status', {'msg': 'Running YOLO + MediaPipe...', 'pct': 10}, room=sid)
            proc_data = _process_video_file(path, sid=sid)   # emits progress during processing
            emit('stream_status', {'msg': 'Saving to SQLite...', 'pct': 95}, room=sid)
            _save_video_to_db(filename, proc_data)
            emit('stream_done', {
                'video_id':         proc_data['video_id'],
                'total_frames':     len(proc_data['frames']),
                'frames_with_pose': sum(1 for f in proc_data['frames'] if f['joints']),
                'fps':              proc_data['stored_fps'],
            }, room=sid)
        except Exception as e:
            emit('stream_error', {'msg': str(e)}, room=sid)
        finally:
            _upload_state.pop(sid, None)

    thread = threading.Thread(target=process, daemon=True)
    thread.start()

# ── Live camera: browser sends JPEG frames, server returns pose ──

@socketio.on('live_frame')
def live_frame(data):
    """
    Receive one JPEG frame (base64) from browser camera.
    Process with YOLO + MediaPipe and emit pose JSON back.

    WebRTC note:
      In production this frame would arrive via RTCPeerConnection
      (H.264/VP8 video track, RTP transport).  The pose result would
      return via RTCDataChannel.  Here WebSocket carries both.
    """
    if not AI_AVAILABLE:
        emit('live_pose', {'joints': None, 'error': 'AI unavailable'})
        return
    try:
        img_bytes = base64.b64decode(data['jpeg'])
        nparr     = np.frombuffer(img_bytes, np.uint8)
        frame     = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            emit('live_pose', {'joints': None}); return

        h, w = frame.shape[:2]
        joints = _extract_pose_from_frame(frame, w, h)
        emit('live_pose', {'joints': joints})
    except Exception as e:
        emit('live_pose', {'joints': None, 'error': str(e)})

# ============================================================
# 13. Core AI Processing Helpers
# ============================================================
def _extract_pose_from_frame(frame, width, height):
    """Run YOLO + MediaPipe on one BGR frame. Returns joints list or None."""
    yolo_res = yolo_model.track(frame, persist=True, verbose=False, classes=[0])
    if yolo_res[0].boxes.id is None or len(yolo_res[0].boxes.xyxy) == 0:
        return None

    boxes = yolo_res[0].boxes.xyxy.cpu().numpy().astype(int)
    confs = yolo_res[0].boxes.conf.cpu().numpy()
    best  = int(confs.argmax())
    x1, y1, x2, y2 = boxes[best]

    pw   = max(40, int((x2-x1)*0.25)); ph = max(40, int((y2-y1)*0.25))
    x1c  = max(0, x1-pw);  y1c = max(0, y1-ph)
    x2c  = min(width, x2+pw); y2c = min(height, y2+ph)
    crop = frame[y1c:y2c, x1c:x2c]
    if crop.size == 0: return None

    rgb    = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = pose_landmarker.detect(mp_img)
    if not result.pose_landmarks: return None

    lms  = result.pose_landmarks[0]
    wlms = result.pose_world_landmarks[0] if result.pose_world_landmarks else lms
    cw, ch = x2c-x1c, y2c-y1c
    joints = []
    for lm, wlm in zip(lms, wlms):
        gx = (x1c + float(lm.x)*cw) / width
        gy = (y1c + float(lm.y)*ch) / height
        joints.append({
            'x': round(gx, 4), 'y': round(gy, 4),
            'z': round(float(lm.z), 4), 'v': round(float(lm.visibility or 0), 3),
            'wx': round(float(wlm.x), 3), 'wy': round(float(wlm.y), 3),
            'wz': round(float(wlm.z), 3),
        })
    return joints if len(joints) == 33 else None


def _process_video_file(video_path, sid=None):
    """
    Process a video file frame-by-frame.
    If sid is provided, emits real-time progress via SocketIO.
    """
    cap    = cv2.VideoCapture(video_path)
    fps    = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or fps > 240: fps = 30
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

    step        = max(1, round(fps / 15))
    stored_fps  = fps / step
    all_frames  = []
    frame_idx   = 0
    good        = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        if frame_idx % step != 0:
            frame_idx += 1; continue

        fd = {'frame': frame_idx, 'joints': None}
        joints = _extract_pose_from_frame(frame, width, height)
        if joints:
            fd['joints'] = joints
            good += 1

        all_frames.append(fd)

        # Emit real-time frame pose via SocketIO (streaming mode)
        if sid and fd['joints']:
            pct = min(90, int(10 + 80 * frame_idx / total))
            socketio.emit('stream_frame', {
                'frame_idx':    len(all_frames) - 1,
                'joints':       fd['joints'],
                'pct':          pct,
                'stored_fps':   stored_fps,
                'width':        width,
                'height':       height,
            }, room=sid)

        frame_idx += 1

    cap.release()
    return {
        'original_fps': fps, 'stored_fps': stored_fps,
        'width': width, 'height': height, 'frames': all_frames,
    }


def _save_video_to_db(filename, data):
    """Insert processed video record into SQLite and attach video_id to data dict."""
    pose_json = json.dumps({
        'fps': data['stored_fps'], 'width': data['width'],
        'height': data['height'], 'frames': data['frames'],
    }, separators=(',', ':'))
    conn = get_db()
    cur  = conn.execute(
        'INSERT INTO dance_videos (title,fps,codec,uploader_id,pose_data_json) VALUES(?,?,?,1,?)',
        (filename, int(data['original_fps']), 'AI Processed', pose_json)
    )
    data['video_id'] = cur.lastrowid
    conn.commit(); conn.close()


# ============================================================
# 14. Entry point
# ============================================================
if __name__ == '__main__':
    init_db()
    upgrade_db()
    print("\n✅ PoseSync 3D v2  →  http://127.0.0.1:5000")
    print("   New:  /live   (real-time camera mode)")
    print("   New:  /export_bvh/<id>  (Blender/Unity BVH download)\n")
    socketio.run(app, debug=True, port=5000, allow_unsafe_werkzeug=True)
