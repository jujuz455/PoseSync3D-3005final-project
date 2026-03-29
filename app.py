import os
import json
import sqlite3
from flask import Flask, render_template, request, jsonify, redirect, url_for

# ============================================================
# 1. Optional AI Imports (MediaPipe Tasks API 0.10.x)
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
        raise FileNotFoundError(f"'{POSE_MODEL}' not found.")

    print("正在加载 AI 模型...")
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
    print("✅ AI models loaded (YOLO + MediaPipe Tasks API)")

except Exception as e:
    print(f"⚠️  AI libraries not available: {e}")
    print("   Database / VRM viewer features fully functional.")

# ============================================================
# 2. Flask App Setup
# ============================================================
app = Flask(__name__)
UPLOAD_FOLDER  = 'static/uploads'
DB_FILE        = 'posesync.db'
VRM_STATIC_PATH = 'uploads/miku.vrm'   # no spaces in filename

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ============================================================
# 3. Database Helpers
# ============================================================
def get_db_connection():
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn

def init_db():
    if not os.path.exists(DB_FILE):
        conn = get_db_connection()
        with open('schema.sql', 'r') as f:
            conn.executescript(f.read())
        conn.commit()
        conn.close()
        print("✅ Database initialised from schema.sql")

def upgrade_db():
    """Safely add new columns without breaking existing data."""
    conn = get_db_connection()
    try:
        conn.execute('ALTER TABLE dance_videos ADD COLUMN pose_data_json TEXT')
        conn.commit()
    except sqlite3.OperationalError:
        pass   # column already exists
    conn.close()

# ============================================================
# 4. Routes — Dashboard (Main query: 3-table JOIN)
# ============================================================
@app.route('/')
def index():
    conn          = get_db_connection()
    search_query  = request.args.get('search', '')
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
    if search_query:
        sql    += ' AND v.title LIKE ?'
        params.append('%' + search_query + '%')
    if status_filter != 'All':
        sql    += ' AND rt.status = ?'
        params.append(status_filter)
    sql += ' ORDER BY rt.task_id DESC'

    tasks   = conn.execute(sql, params).fetchall()
    avatars = conn.execute('SELECT avatar_id, avatar_name, rigging_type FROM ai_avatars ORDER BY avatar_name').fetchall()
    videos  = conn.execute('SELECT video_id, title FROM dance_videos ORDER BY title').fetchall()

    # Stats for dashboard cards
    stats = conn.execute('''
        SELECT
            COUNT(*) AS total,
            SUM(status = "Completed")  AS completed,
            SUM(status = "Processing") AS processing,
            SUM(status = "Pending")    AS pending
        FROM render_tasks
    ''').fetchone()

    conn.close()
    return render_template('index.html', tasks=tasks, avatars=avatars, videos=videos,
                           current_search=search_query, current_status=status_filter,
                           stats=stats)

# ============================================================
# 5. Routes — Render Task CRUD
# ============================================================
@app.route('/assign_task', methods=['POST'])
def assign_task():
    conn = get_db_connection()
    conn.execute(
        'INSERT INTO render_tasks (video_id, avatar_id, status, progress_percent) VALUES (?,?,\'Pending\',0)',
        (request.form['video_id'], request.form['avatar_id'])
    )
    conn.commit(); conn.close()
    return redirect(url_for('index'))

@app.route('/update_task/<int:task_id>', methods=['POST'])
def update_task(task_id):
    new_status = request.form['status']
    progress   = 100 if new_status == 'Completed' else (50 if new_status == 'Processing' else 0)
    conn = get_db_connection()
    conn.execute('UPDATE render_tasks SET status=?, progress_percent=? WHERE task_id=?',
                 (new_status, progress, task_id))
    conn.commit(); conn.close()
    return redirect(url_for('index'))

@app.route('/delete_task/<int:task_id>', methods=['POST'])
def delete_task(task_id):
    conn = get_db_connection()
    conn.execute('DELETE FROM render_tasks WHERE task_id=?', (task_id,))
    conn.commit(); conn.close()
    return redirect(url_for('index'))

# ============================================================
# 6. Routes — Avatar Detail (Secondary drill-down query)
# ============================================================
@app.route('/avatar/<int:avatar_id>')
def avatar_detail(avatar_id):
    conn = get_db_connection()
    avatar = conn.execute('SELECT * FROM ai_avatars WHERE avatar_id=?', (avatar_id,)).fetchone()
    rendered_videos = conn.execute('''
        SELECT v.title, rt.status, rt.progress_percent, rt.task_id
        FROM render_tasks rt
        JOIN dance_videos v ON rt.video_id = v.video_id
        WHERE rt.avatar_id = ?
        ORDER BY rt.status DESC, rt.task_id DESC
    ''', (avatar_id,)).fetchall()
    conn.close()
    return render_template('avatar_detail.html', avatar=avatar, rendered_videos=rendered_videos)

# ============================================================
# 7. Routes — Video Library (N:N demo)
# ============================================================
@app.route('/videos')
def videos():
    conn = get_db_connection()
    videos_list = conn.execute('''
        SELECT dv.video_id, dv.title, dv.fps, dv.codec,
               u.username,
               GROUP_CONCAT(ms.style_name, ', ') AS style_names,
               CASE WHEN dv.pose_data_json IS NOT NULL THEN 1 ELSE 0 END AS has_pose
        FROM dance_videos dv
        LEFT JOIN users u              ON dv.uploader_id = u.user_id
        LEFT JOIN video_style_tags vst ON dv.video_id    = vst.video_id
        LEFT JOIN motion_styles ms     ON vst.style_id   = ms.style_id
        GROUP BY dv.video_id
        ORDER BY dv.video_id DESC
    ''').fetchall()
    all_styles = conn.execute('SELECT style_id, style_name FROM motion_styles ORDER BY style_name').fetchall()
    users      = conn.execute('SELECT user_id, username FROM users ORDER BY username').fetchall()
    conn.close()
    return render_template('videos.html', videos=videos_list, all_styles=all_styles, users=users)

@app.route('/add_video', methods=['POST'])
def add_video():
    conn = get_db_connection()
    conn.execute('INSERT INTO dance_videos (title, fps, codec, uploader_id) VALUES (?,?,?,?)',
                 (request.form['title'], request.form.get('fps', 30.0),
                  request.form.get('codec', 'H.264'), request.form.get('uploader_id', 1)))
    conn.commit(); conn.close()
    return redirect(url_for('videos'))

@app.route('/delete_video/<int:video_id>', methods=['POST'])
def delete_video(video_id):
    conn = get_db_connection()
    conn.execute('DELETE FROM dance_videos WHERE video_id=?', (video_id,))
    conn.commit(); conn.close()
    return redirect(url_for('videos'))

@app.route('/add_style_tag', methods=['POST'])
def add_style_tag():
    conn = get_db_connection()
    conn.execute('INSERT OR IGNORE INTO video_style_tags (video_id, style_id) VALUES (?,?)',
                 (request.form['video_id'], request.form['style_id']))
    conn.commit(); conn.close()
    return redirect(url_for('videos'))

# ============================================================
# 8. Routes — AI Upload Page
# ============================================================
@app.route('/upload_page')
def upload_page():
    return render_template('upload.html', ai_available=AI_AVAILABLE)

@app.route('/upload', methods=['POST'])
def upload_video():
    if not AI_AVAILABLE:
        return jsonify({'error': 'AI not available on this server.'}), 503
    if 'video' not in request.files:
        return jsonify({'error': 'No video file provided'}), 400

    file = request.files['video']
    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)

    try:
        data = process_video(path)
        pose_json = json.dumps({
            'fps':    data['stored_fps'],
            'width':  data['width'],
            'height': data['height'],
            'frames': data['frames'],
        }, separators=(',', ':'))

        conn = get_db_connection()
        cur  = conn.execute(
            'INSERT INTO dance_videos (title, fps, codec, uploader_id, pose_data_json) VALUES (?,?,?,1,?)',
            (file.filename, int(data['original_fps']), 'AI Processed', pose_json)
        )
        video_id = cur.lastrowid
        conn.commit(); conn.close()

        return jsonify({
            'video_id':          video_id,
            'fps':               data['original_fps'],
            'stored_fps':        data['stored_fps'],
            'total_frames':      len(data['frames']),
            'frames_with_pose':  sum(1 for f in data['frames'] if f['joints']),
        })
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({'error': str(e)}), 500

# ============================================================
# 9. Routes — VRM Viewer
# ============================================================
@app.route('/viewer/<int:video_id>')
def vrm_viewer(video_id):
    conn = get_db_connection()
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
# 10. AI Video Processing (MediaPipe Tasks API)
# ============================================================
def process_video(video_path):
    cap    = cv2.VideoCapture(video_path)
    fps    = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or fps > 240: fps = 30
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frame_step  = max(1, round(fps / 15))   # store ≤15 fps
    stored_fps  = fps / frame_step
    all_frames  = []
    frame_idx   = 0
    good_frames = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        if frame_idx % frame_step != 0:
            frame_idx += 1; continue

        frame_data = {'frame': frame_idx, 'joints': None}

        yolo_res = yolo_model.track(frame, persist=True, verbose=False, classes=[0])
        if yolo_res[0].boxes.id is not None and len(yolo_res[0].boxes.xyxy) > 0:
            boxes  = yolo_res[0].boxes.xyxy.cpu().numpy().astype(int)
            confs  = yolo_res[0].boxes.conf.cpu().numpy()
            best   = int(confs.argmax())
            x1, y1, x2, y2 = boxes[best]

            pw   = max(40, int((x2 - x1) * 0.25))
            ph   = max(40, int((y2 - y1) * 0.25))
            x1c  = max(0, x1 - pw);  y1c  = max(0, y1 - ph)
            x2c  = min(width, x2 + pw); y2c  = min(height, y2 + ph)
            crop = frame[y1c:y2c, x1c:x2c]

            if crop.size > 0:
                rgb    = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                try:
                    result = pose_landmarker.detect(mp_img)
                    if result.pose_landmarks:
                        lms  = result.pose_landmarks[0]
                        wlms = result.pose_world_landmarks[0] if result.pose_world_landmarks else lms
                        cw, ch = x2c - x1c, y2c - y1c
                        joints = []
                        for lm, wlm in zip(lms, wlms):
                            gx = (x1c + float(lm.x) * cw) / width
                            gy = (y1c + float(lm.y) * ch) / height
                            joints.append({
                                'x':  round(gx, 4),
                                'y':  round(gy, 4),
                                'z':  round(float(lm.z), 4),
                                'v':  round(float(lm.visibility or 0), 3),
                                'wx': round(float(wlm.x), 3),
                                'wy': round(float(wlm.y), 3),
                                'wz': round(float(wlm.z), 3),
                            })
                        if len(joints) == 33:
                            frame_data['joints'] = joints
                            good_frames += 1
                except Exception as e:
                    print(f"  Pose error frame {frame_idx}: {e}")

        all_frames.append(frame_data)
        frame_idx += 1

    cap.release()
    print(f"✅ {len(all_frames)} frames stored, {good_frames} with pose data")
    return {'original_fps': fps, 'stored_fps': stored_fps,
            'width': width, 'height': height, 'frames': all_frames}


if __name__ == '__main__':
    init_db()
    upgrade_db()
    print("\n✅ PoseSync 3D → http://127.0.0.1:5000\n")
    app.run(debug=True, port=5000)
