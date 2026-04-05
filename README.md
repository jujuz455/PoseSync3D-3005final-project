#  PoseSync 3D
(for 3005demo only )
https://youtu.be/wk2ksWPS3MY
> COMP 3005 Final Project · SQLite3 · Flask · AI Motion Capture · VRM Avatar Animation

PoseSync 3D is an AI-powered dance video rendering platform. It extracts human pose keypoints from uploaded dance videos using **YOLOv8 + MediaPipe**, stores the motion data in a **SQLite3** database, and replays the movements on a 3D VRM avatar rendered in the browser with **Three.js**.

3D Model: MW Miku by misfitworks (https://booth.pm/zh-cn/items/6290737)

Note: This project uses AI (MediaPipe) only for real-time human pose estimation. No 3D model data from the assets was used for AI training or machine learning purposes.
---

## Features

| Feature | Description |
|---|---|
| Render Task Queue | Dashboard to manage avatar rendering jobs with full CRUD |
|  AI Motion Extractor | Upload a video → YOLO tracks the person → MediaPipe extracts 33 pose keypoints per frame |
| VRM Avatar Viewer | Plays back extracted motion data on a 3D VRM avatar in real time |
| Video Library | Browse all dance videos with N:N style tags (Hip Hop, Ballet, Street…) |
| Avatar Detail | Drill-down page showing all render tasks for a specific avatar |

---

## Database Schema

Built on **SQLite3** with raw SQL — no ORM.

```
users ──(1:N)──► dance_videos ──(N:N)──► ai_avatars
                      │                  (via render_tasks)
                   (N:N)
                      │
                 motion_styles
                 (via video_style_tags)
```

| Table | Description |
|---|---|
| `users` | Platform users who upload videos |
| `dance_videos` | Uploaded videos + AI-extracted pose JSON |
| `ai_avatars` | Available 3D avatar models |
| `motion_styles` | Dance style tags (Hip Hop, Ballet, Contemporary…) |
| `render_tasks` | **N:N** — videos × avatars, with status & progress |
| `video_style_tags` | **N:N** — videos × styles |

---

##  Setup

### 1. Clone & install dependencies

```bash
git clone <repo-url>
cd posesync-3d

python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download AI model

```bash
curl -L "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task" \
     -o pose_landmarker_lite.task
```

### 3. Add the VRM avatar

Place your VRM file at:
```
static/uploads/miku.vrm
```

### 4. Run

```bash
python app.py
```

Open **http://127.0.0.1:5000**

> The SQLite database (`posesync.db`) is created automatically on first run with seed data.

---

## 📂 Project Structure

```
posesync-3d/
├── app.py                    # Flask app — all raw SQL queries
├── schema.sql                # DB schema + seed data
├── requirements.txt
├── pose_landmarker_lite.task # MediaPipe model (download separately)
├── static/
│   └── uploads/
│       └── miku.vrm          # VRM avatar file (add manually)
└── templates/
    ├── index.html            # Dashboard (render task queue)
    ├── videos.html           # Video library (N:N style tags)
    ├── avatar_detail.html    # Avatar detail (secondary query)
    ├── upload.html           # AI motion extractor page
    └── vrm_viewer.html       # Three.js VRM animation viewer
```

---

##  Tech Stack

**Backend**
- Python 3.11 · Flask · SQLite3 (raw SQL, no ORM)
- YOLOv8 (person detection) · MediaPipe Tasks API 0.10.x (pose estimation)

**Frontend**
- Three.js r163 · @pixiv/three-vrm v2 · KalidoKit (MediaPipe → VRM bone retargeting)
- Vanilla JS · CSS (no frameworks)

---

##  Pages

| URL | Description |
|---|---|
| `/` | Dashboard — render task queue with search, filter, CRUD |
| `/videos` | Video library — N:N style tag management |
| `/avatar/<id>` | Avatar detail — secondary drill-down query |
| `/upload_page` | AI motion extractor — upload a dance video |
| `/viewer/<id>` | VRM viewer — 3D avatar animation playback |

---

## SQL Highlights

**Main dashboard query (3-table JOIN + optional filter):**
```sql
SELECT rt.task_id, v.title, a.avatar_name, rt.status, rt.progress_percent
FROM render_tasks rt
JOIN dance_videos v ON rt.video_id  = v.video_id
JOIN ai_avatars   a ON rt.avatar_id = a.avatar_id
WHERE v.title LIKE ?        -- optional search
  AND rt.status = ?         -- optional filter
ORDER BY rt.task_id DESC;
```

**N:N query — videos with style tags:**
```sql
SELECT dv.video_id, dv.title,
       GROUP_CONCAT(ms.style_name, ', ') AS style_names
FROM dance_videos dv
LEFT JOIN video_style_tags vst ON dv.video_id = vst.video_id
LEFT JOIN motion_styles ms     ON vst.style_id = ms.style_id
GROUP BY dv.video_id;
```

**Secondary drill-down — avatar render history:**
```sql
SELECT v.title, rt.status, rt.progress_percent
FROM render_tasks rt
JOIN dance_videos v ON rt.video_id = v.video_id
WHERE rt.avatar_id = ?;
```
