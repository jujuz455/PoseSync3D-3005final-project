"""
PoseSync 3D — Flask + SocketIO + aiortc WebRTC backend
=======================================================

Transport architecture:
  Signaling  : HTTP / SocketIO (WebSocket)  — SDP offer/answer + ICE candidates
  Media IN   : RTCPeerConnection (RTP/SRTP) — browser camera H.264/VP8 → server
  Pose OUT   : RTCDataChannel   (SCTP/DTLS) — pose JSON → browser
  Fallback   : SocketIO live_frame event    — JPEG→pose (if WebRTC unavailable)

Concurrency:
  Flask-SocketIO runs in threading mode.
  aiortc is asyncio-native, so we spin a dedicated asyncio event loop
  in a daemon thread and schedule all WebRTC coroutines onto it with
  asyncio.run_coroutine_threadsafe().
"""

import os, json, sqlite3, base64, threading, asyncio, logging
import numpy as np

from flask import (Flask, render_template, request,
                   jsonify, redirect, url_for, Response)
from flask_socketio import SocketIO, emit, join_room

# ── aiortc ────────────────────────────────────────────────────────
from aiortc import RTCPeerConnection, RTCSessionDescription, MediaStreamTrack

# ============================================================
# 1. Dedicated asyncio event loop for aiortc
#    (runs in its own daemon thread so Flask threading is unaffected)
# ============================================================
_rtc_loop = asyncio.new_event_loop()

def _start_rtc_loop():
    asyncio.set_event_loop(_rtc_loop)
    _rtc_loop.run_forever()

threading.Thread(target=_start_rtc_loop, daemon=True, name='aiortc-loop').start()

def _run_async(coro):
    """Schedule a coroutine on the aiortc loop and return its Future."""
    return asyncio.run_coroutine_threadsafe(coro, _rtc_loop)

# Active PeerConnections: sid → RTCPeerConnection
_peer_connections: dict[str, RTCPeerConnection] = {}

# ============================================================
# 2. Optional AI Imports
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
# 3. Flask + SocketIO
# ============================================================
app = Flask(__name__)
app.config['SECRET_KEY'] = 'posesync-dev-secret'
socketio = SocketIO(app, async_mode='threading', cors_allowed_origins='*',
                    logger=False, engineio_logger=False)

UPLOAD_FOLDER      = 'static/uploads'
VRM_AVATAR_FOLDER  = 'static/uploads/avatars'
DB_FILE            = 'posesync.db'
VRM_STATIC_PATH    = 'uploads/miku.vrm'   # legacy fallback
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(VRM_AVATAR_FOLDER, exist_ok=True)

# ICE servers — Google public STUN + optional TURN
# For LAN-only usage STUN alone is sufficient.
# Add TURN credentials here for cross-NAT production deployments.
ICE_SERVERS = [
    {'urls': 'stun:stun.l.google.com:19302'},
    {'urls': 'stun:stun1.l.google.com:19302'},
]

# ============================================================
# 4. Database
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
    migrations = [
        ('dance_videos', 'pose_data_json TEXT'),
        ('ai_avatars',   'vrm_file TEXT'),
    ]
    for table, col_def in migrations:
        try:
            conn.execute(f'ALTER TABLE {table} ADD COLUMN {col_def}')
            conn.commit()
        except sqlite3.OperationalError:
            pass
    conn.close()

# ============================================================
# 5. Core AI Processing
# ============================================================
def _extract_pose_from_frame(frame_bgr, width, height):
    """
    Run YOLO person detection then MediaPipe pose on one BGR numpy frame.
    Returns list of 33 joint dicts or None.
    """
    yolo_res = yolo_model.track(frame_bgr, persist=True, verbose=False, classes=[0])
    if yolo_res[0].boxes.id is None or len(yolo_res[0].boxes.xyxy) == 0:
        return None

    boxes = yolo_res[0].boxes.xyxy.cpu().numpy().astype(int)
    confs = yolo_res[0].boxes.conf.cpu().numpy()
    best  = int(confs.argmax())
    x1, y1, x2, y2 = boxes[best]

    pw = max(40, int((x2-x1)*0.25)); ph = max(40, int((y2-y1)*0.25))
    x1c = max(0,x1-pw); y1c = max(0,y1-ph)
    x2c = min(width,x2+pw); y2c = min(height,y2+ph)
    crop = frame_bgr[y1c:y2c, x1c:x2c]
    if crop.size == 0:
        return None

    rgb    = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = pose_landmarker.detect(mp_img)
    if not result.pose_landmarks:
        return None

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
    cap    = cv2.VideoCapture(video_path)
    fps    = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or fps > 240: fps = 30
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

    step       = max(1, round(fps / 15))
    stored_fps = fps / step
    all_frames = []
    frame_idx  = 0
    good       = 0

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

        if sid and fd['joints']:
            pct = min(90, int(10 + 80 * frame_idx / total))
            socketio.emit('stream_frame', {
                'frame_idx': len(all_frames)-1,
                'joints':    fd['joints'],
                'pct':       pct,
                'stored_fps': stored_fps,
                'width':     width,
                'height':    height,
            }, room=sid)

        frame_idx += 1

    cap.release()
    return {'original_fps': fps, 'stored_fps': stored_fps,
            'width': width, 'height': height, 'frames': all_frames}


def _save_video_to_db(filename, data):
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
# 6. WebRTC Video Track Handler (aiortc)
#
#  PoseVideoTrack wraps the incoming RTP video track from the browser.
#  It decodes each RTP frame (via PyAV) into a numpy BGR array,
#  runs YOLO + MediaPipe, then sends pose JSON back on the DataChannel.
# ============================================================
class PoseVideoTrack:
    """
    Consumes frames from an aiortc VideoStreamTrack.
    Runs YOLO + MediaPipe on each frame in a thread pool
    (CPU-bound work must not block the asyncio loop).
    Pose JSON is sent to the browser via RTCDataChannel.
    """
    def __init__(self, track: MediaStreamTrack, dc, sid: str):
        self.track = track
        self.dc    = dc     # RTCDataChannel to send pose back
        self.sid   = sid
        self._executor = None  # uses default ThreadPoolExecutor

    async def run(self):
        loop = asyncio.get_event_loop()
        _THROTTLE = 3  # process every Nth RTP frame to cap CPU load

        frame_count = 0
        while True:
            try:
                rtp_frame = await self.track.recv()  # aiortc VideoFrame (PyAV)
            except Exception:
                break   # track ended or connection closed

            frame_count += 1
            if frame_count % _THROTTLE != 0:
                continue

            # Convert PyAV VideoFrame → numpy BGR
            # (run_in_executor keeps the asyncio loop free)
            try:
                bgr = await loop.run_in_executor(
                    None, lambda f=rtp_frame: f.to_ndarray(format='bgr24'), )
            except Exception:
                continue

            h, w = bgr.shape[:2]

            # AI inference (CPU-bound → thread pool)
            if AI_AVAILABLE:
                try:
                    joints = await loop.run_in_executor(
                        None, _extract_pose_from_frame, bgr, w, h)
                except Exception:
                    joints = None
            else:
                joints = None

            # Send pose via RTCDataChannel (SCTP/DTLS)
            if self.dc and self.dc.readyState == 'open':
                payload = json.dumps({'joints': joints}, separators=(',', ':'))
                try:
                    self.dc.send(payload)
                except Exception:
                    pass

            # Also mirror to SocketIO room for skeleton overlay on the video canvas
            socketio.emit('live_pose', {'joints': joints}, room=self.sid)


# ── Async WebRTC offer handler ─────────────────────────────────────
async def _handle_rtc_offer(sid: str, sdp: str, sdp_type: str):
    """
    Called from the SocketIO thread via run_coroutine_threadsafe.
    Creates an RTCPeerConnection, sets up the video track pipeline,
    and returns the SDP answer to the browser via SocketIO.
    """
    # Close any existing PC for this client
    if sid in _peer_connections:
        await _peer_connections[sid].close()

    pc = RTCPeerConnection()
    _peer_connections[sid] = pc
    data_channel = None

    @pc.on('datachannel')
    def on_datachannel(channel):
        nonlocal data_channel
        data_channel = channel

    @pc.on('connectionstatechange')
    async def on_state():
        state = pc.connectionState
        socketio.emit('rtc_state', {'state': state}, room=sid)
        if state in ('failed', 'closed'):
            _peer_connections.pop(sid, None)

    @pc.on('track')
    async def on_track(track):
        if track.kind != 'video':
            return
        socketio.emit('rtc_state', {'state': 'track_received'}, room=sid)
        handler = PoseVideoTrack(track, data_channel, sid)
        asyncio.ensure_future(handler.run(), loop=_rtc_loop)

    # Set remote description (browser's offer)
    offer = RTCSessionDescription(sdp=sdp, type=sdp_type)
    await pc.setRemoteDescription(offer)

    # Create and set local description (server's answer)
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)

    # Send answer back to browser over SocketIO
    socketio.emit('rtc_answer', {
        'sdp':  pc.localDescription.sdp,
        'type': pc.localDescription.type,
    }, room=sid)


async def _handle_rtc_ice(sid: str, candidate_dict: dict):
    """Add a browser ICE candidate to the server's RTCPeerConnection."""
    pc = _peer_connections.get(sid)
    if not pc:
        return
    from aiortc.sdp import candidate_from_sdp
    try:
        # aiortc expects RTCIceCandidate object
        parts = candidate_dict.get('candidate', '')
        if not parts:
            return
        cand = candidate_from_sdp(parts.replace('candidate:', ''))
        cand.sdpMid        = candidate_dict.get('sdpMid', '0')
        cand.sdpMLineIndex = candidate_dict.get('sdpMLineIndex', 0)
        await pc.addIceCandidate(cand)
    except Exception as e:
        logging.debug(f"ICE candidate error: {e}")


async def _close_rtc(sid: str):
    pc = _peer_connections.pop(sid, None)
    if pc:
        await pc.close()

# ============================================================
# 7. SocketIO — Signaling + Streaming
# ============================================================
@socketio.on('connect')
def on_connect():
    join_room(request.sid)
    emit('server_ready', {'ai': AI_AVAILABLE, 'ice_servers': ICE_SERVERS})

@socketio.on('disconnect')
def on_disconnect():
    _run_async(_close_rtc(request.sid))

# ── WebRTC signaling ────────────────────────────────────────────────
@socketio.on('rtc_offer')
def on_rtc_offer(data):
    """Browser sends SDP offer → schedule async handler on aiortc loop."""
    _run_async(_handle_rtc_offer(request.sid, data['sdp'], data['type']))

@socketio.on('rtc_ice')
def on_rtc_ice(data):
    """Browser sends ICE candidate."""
    _run_async(_handle_rtc_ice(request.sid, data))

# ── SocketIO fallback (JPEG → pose) for browsers without WebRTC ────
@socketio.on('live_frame')
def on_live_frame(data):
    if not AI_AVAILABLE:
        emit('live_pose', {'joints': None, 'error': 'AI unavailable'})
        return
    try:
        img_bytes = base64.b64decode(data['jpeg'])
        nparr     = np.frombuffer(img_bytes, np.uint8)
        frame     = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            emit('live_pose', {'joints': None}); return
        h, w   = frame.shape[:2]
        joints = _extract_pose_from_frame(frame, w, h)
        emit('live_pose', {'joints': joints})
    except Exception as e:
        emit('live_pose', {'joints': None, 'error': str(e)})

# ── Streaming upload (chunked file → process → stream frames back) ──
_upload_state: dict = {}

@socketio.on('stream_upload_start')
def stream_upload_start(data):
    sid      = request.sid
    filename = data.get('filename', 'upload.mp4')
    path     = os.path.join(UPLOAD_FOLDER, f'stream_{sid[:8]}_{filename}')
    _upload_state[sid] = {'path': path, 'buf': open(path, 'wb'), 'filename': filename}
    emit('stream_upload_ready', {})

@socketio.on('stream_upload_chunk')
def stream_upload_chunk(data):
    state = _upload_state.get(request.sid)
    if state:
        state['buf'].write(base64.b64decode(data['chunk']))

@socketio.on('stream_upload_done')
def stream_upload_done(_):
    sid   = request.sid
    state = _upload_state.get(sid)
    if not state: return
    state['buf'].close()

    if not AI_AVAILABLE:
        emit('stream_error', {'msg': 'AI not available'}); return

    def process():
        try:
            emit('stream_status', {'msg': 'Running YOLO + MediaPipe…', 'pct': 10}, room=sid)
            data = _process_video_file(state['path'], sid=sid)
            emit('stream_status', {'msg': 'Saving to SQLite…', 'pct': 95}, room=sid)
            _save_video_to_db(state['filename'], data)
            emit('stream_done', {
                'video_id':         data['video_id'],
                'total_frames':     len(data['frames']),
                'frames_with_pose': sum(1 for f in data['frames'] if f['joints']),
                'fps':              data['stored_fps'],
            }, room=sid)
        except Exception as e:
            emit('stream_error', {'msg': str(e)}, room=sid)
        finally:
            _upload_state.pop(sid, None)

    threading.Thread(target=process, daemon=True).start()

# ============================================================
# 8. HTTP Routes
# ============================================================
@app.route('/')
def index():
    conn   = get_db()
    search = request.args.get('search', '')
    sf     = request.args.get('status', 'All')
    sql    = '''
        SELECT rt.task_id, v.title AS video_title, a.avatar_name,
               rt.status, rt.progress_percent, a.avatar_id
        FROM render_tasks rt
        JOIN dance_videos v ON rt.video_id  = v.video_id
        JOIN ai_avatars   a ON rt.avatar_id = a.avatar_id
        WHERE 1=1
    '''
    params = []
    if search: sql += ' AND v.title LIKE ?'; params.append('%'+search+'%')
    if sf != 'All': sql += ' AND rt.status = ?'; params.append(sf)
    sql += ' ORDER BY rt.task_id DESC'
    tasks   = conn.execute(sql, params).fetchall()
    avatars = conn.execute('SELECT avatar_id, avatar_name, rigging_type FROM ai_avatars').fetchall()
    videos  = conn.execute('SELECT video_id, title FROM dance_videos ORDER BY title').fetchall()
    stats   = conn.execute('''SELECT COUNT(*) total,
        SUM(status="Completed") completed,
        SUM(status="Processing") processing,
        SUM(status="Pending") pending FROM render_tasks''').fetchone()
    conn.close()
    return render_template('index.html', tasks=tasks, avatars=avatars, videos=videos,
                           current_search=search, current_status=sf, stats=stats)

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
    conn.execute('UPDATE render_tasks SET status=?,progress_percent=? WHERE task_id=?', (s,p,task_id))
    conn.commit(); conn.close()
    return redirect(url_for('index'))

@app.route('/delete_task/<int:task_id>', methods=['POST'])
def delete_task(task_id):
    conn = get_db()
    conn.execute('DELETE FROM render_tasks WHERE task_id=?', (task_id,))
    conn.commit(); conn.close()
    return redirect(url_for('index'))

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

@app.route('/upload_page')
def upload_page():
    return render_template('upload.html', ai_available=AI_AVAILABLE)

@app.route('/upload', methods=['POST'])
def upload_video():
    if not AI_AVAILABLE: return jsonify({'error': 'AI not available'}), 503
    if 'video' not in request.files: return jsonify({'error': 'No video'}), 400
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

@app.route('/viewer/<int:video_id>')
def vrm_viewer(video_id):
    conn = get_db()
    row  = conn.execute(
        'SELECT title, fps, pose_data_json FROM dance_videos WHERE video_id=?', (video_id,)
    ).fetchone()
    if not row:
        conn.close(); return 'Video not found', 404

    # Determine VRM: ?avatar_id= param → render_tasks lookup → legacy fallback
    avatar_id = request.args.get('avatar_id', type=int)
    vrm_path  = None

    if avatar_id:
        av = conn.execute(
            'SELECT vrm_file FROM ai_avatars WHERE avatar_id=?', (avatar_id,)
        ).fetchone()
        if av and av['vrm_file']:
            vrm_path = av['vrm_file']

    if not vrm_path:
        rt = conn.execute('''
            SELECT a.avatar_id, a.vrm_file FROM render_tasks rt
            JOIN ai_avatars a ON rt.avatar_id = a.avatar_id
            WHERE rt.video_id = ? AND a.vrm_file IS NOT NULL
            ORDER BY rt.task_id DESC LIMIT 1
        ''', (video_id,)).fetchone()
        if rt:
            vrm_path  = rt['vrm_file']
            avatar_id = rt['avatar_id']

    if not vrm_path:
        vrm_path = VRM_STATIC_PATH   # legacy miku.vrm fallback

    # All avatars that have a VRM file (for the in-page picker)
    avatars   = conn.execute(
        'SELECT avatar_id, avatar_name FROM ai_avatars WHERE vrm_file IS NOT NULL ORDER BY avatar_name'
    ).fetchall()
    conn.close()

    vrm_url   = url_for('static', filename=vrm_path)
    pose_json = row['pose_data_json'] or json.dumps({'fps':15,'width':1280,'height':720,'frames':[]})
    return render_template('vrm_viewer.html',
                           video_id=video_id, video_title=row['title'],
                           vrm_url=vrm_url, pose_data_json=pose_json,
                           avatars=avatars, current_avatar_id=avatar_id)

@app.route('/export_bvh/<int:video_id>')
def export_bvh(video_id):
    from bvh_utils import pose_json_to_bvh
    conn = get_db()
    row  = conn.execute('SELECT title, pose_data_json FROM dance_videos WHERE video_id=?',
                        (video_id,)).fetchone()
    conn.close()
    if not row or not row['pose_data_json']:
        return 'No pose data — upload via AI Extractor first.', 404
    try:
        bvh_bytes = pose_json_to_bvh(json.loads(row['pose_data_json']), row['title'])
        safe      = ''.join(c if c.isalnum() or c in '-_' else '_' for c in row['title'])
        return Response(bvh_bytes, mimetype='application/octet-stream',
                        headers={'Content-Disposition': f'attachment; filename="{safe}.bvh"'})
    except Exception as e:
        return f'BVH export failed: {e}', 500

@app.route('/avatars')
def avatars_page():
    conn    = get_db()
    avatars = conn.execute('SELECT * FROM ai_avatars ORDER BY avatar_id DESC').fetchall()
    conn.close()
    return render_template('avatars.html', avatars=avatars)

@app.route('/upload_avatar', methods=['POST'])
def upload_avatar():
    name         = request.form.get('avatar_name', '').strip()
    rigging_type = request.form.get('rigging_type', 'Full Body Humanoid').strip()
    vrm_f        = request.files.get('vrm_file')

    if not name:
        return 'Avatar name is required', 400
    if not vrm_f or not vrm_f.filename.lower().endswith('.vrm'):
        return 'A .vrm file is required', 400

    import uuid
    safe_name = ''.join(c if c.isalnum() or c in '-_.' else '_' for c in vrm_f.filename)
    filename  = f'{uuid.uuid4().hex[:8]}_{safe_name}'
    vrm_f.save(os.path.join(VRM_AVATAR_FOLDER, filename))

    vrm_path = f'uploads/avatars/{filename}'
    conn = get_db()
    conn.execute(
        'INSERT INTO ai_avatars (avatar_name, rigging_type, vrm_file) VALUES (?, ?, ?)',
        (name, rigging_type, vrm_path)
    )
    conn.commit(); conn.close()
    return redirect(url_for('avatars_page'))

@app.route('/delete_avatar/<int:avatar_id>', methods=['POST'])
def delete_avatar(avatar_id):
    conn   = get_db()
    avatar = conn.execute('SELECT vrm_file FROM ai_avatars WHERE avatar_id=?', (avatar_id,)).fetchone()
    if avatar and avatar['vrm_file']:
        full_path = os.path.join('static', avatar['vrm_file'])
        if os.path.exists(full_path):
            os.remove(full_path)
    conn.execute('DELETE FROM ai_avatars WHERE avatar_id=?', (avatar_id,))
    conn.commit(); conn.close()
    return redirect(url_for('avatars_page'))

@app.route('/live')
def live_viewer():
    avatar_id = request.args.get('avatar_id', type=int)
    conn      = get_db()
    # Fetch all avatars that have a VRM file uploaded (includes vrm_file for lookup below)
    avatars   = conn.execute(
        'SELECT avatar_id, avatar_name, vrm_file FROM ai_avatars WHERE vrm_file IS NOT NULL ORDER BY avatar_name'
    ).fetchall()
    conn.close()

    # Pick VRM: URL param → first available → legacy fallback
    vrm_path = None
    for av in avatars:
        if av['avatar_id'] == avatar_id:
            vrm_path = av['vrm_file']
            break
    if not vrm_path and avatars:
        vrm_path  = avatars[0]['vrm_file']
        avatar_id = avatars[0]['avatar_id']

    vrm_url = url_for('static', filename=vrm_path) if vrm_path else url_for('static', filename=VRM_STATIC_PATH)
    return render_template('live_viewer.html',
                           ai_available=AI_AVAILABLE,
                           vrm_url=vrm_url,
                           avatars=avatars,
                           current_avatar_id=avatar_id)

# ============================================================
# 9. Entry point
# ============================================================
if __name__ == '__main__':
    init_db()
    upgrade_db()
    print("\n✅ PoseSync 3D v3 (WebRTC)  →  http://127.0.0.1:5000")
    print("   /live          — real-time WebRTC camera mode")
    print("   /export_bvh/id — BVH download for Blender/Unity/Maya\n")
    socketio.run(app, debug=True, port=5000, allow_unsafe_werkzeug=True)
