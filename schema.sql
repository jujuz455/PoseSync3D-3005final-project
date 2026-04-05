-- ============================================================
-- PoseSync 3D - Database Schema
-- COMP 3005 Final Project
-- ============================================================

-- Entity 1: users
CREATE TABLE IF NOT EXISTS users (
    user_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    username   TEXT NOT NULL UNIQUE,
    email      TEXT NOT NULL UNIQUE,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- Entity 2: ai_avatars
CREATE TABLE IF NOT EXISTS ai_avatars (
    avatar_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    avatar_name  TEXT NOT NULL,
    rigging_type TEXT NOT NULL,
    model_file   TEXT DEFAULT 'default.fbx',
    vrm_file     TEXT DEFAULT NULL,  -- path relative to static/, e.g. uploads/avatars/miku.vrm
    created_at   DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- Entity 3: dance_videos (1:N with users)
CREATE TABLE IF NOT EXISTS dance_videos (
    video_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    title          TEXT NOT NULL,
    fps            REAL DEFAULT 30.0,
    codec          TEXT DEFAULT 'H.264',
    upload_date    DATETIME DEFAULT CURRENT_TIMESTAMP,
    uploader_id    INTEGER REFERENCES users(user_id) ON DELETE SET NULL,
    pose_data_json TEXT  -- AI-extracted pose keyframes (JSON)
);

-- Entity 4: motion_styles
CREATE TABLE IF NOT EXISTS motion_styles (
    style_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    style_name  TEXT NOT NULL UNIQUE,
    description TEXT
);

-- N:N Relationship #1: dance_videos <--> ai_avatars
-- Associative entity with own attributes
CREATE TABLE IF NOT EXISTS render_tasks (
    task_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id         INTEGER NOT NULL REFERENCES dance_videos(video_id) ON DELETE CASCADE,
    avatar_id        INTEGER NOT NULL REFERENCES ai_avatars(avatar_id) ON DELETE CASCADE,
    status           TEXT DEFAULT 'Pending'
                         CHECK(status IN ('Pending','Processing','Completed','Failed')),
    progress_percent INTEGER DEFAULT 0
                         CHECK(progress_percent BETWEEN 0 AND 100),
    created_at       DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- N:N Relationship #2: dance_videos <--> motion_styles
CREATE TABLE IF NOT EXISTS video_style_tags (
    video_id INTEGER NOT NULL REFERENCES dance_videos(video_id) ON DELETE CASCADE,
    style_id INTEGER NOT NULL REFERENCES motion_styles(style_id) ON DELETE CASCADE,
    PRIMARY KEY (video_id, style_id)
);

-- ============================================================
-- Seed Data
-- ============================================================
INSERT INTO users (username, email) VALUES
    ('admin',        'admin@posesync.com'),
    ('alice_dancer', 'alice@example.com'),
    ('bob_creator',  'bob@example.com');

INSERT INTO ai_avatars (avatar_name, rigging_type, model_file) VALUES
    ('Nova - Humanoid',  'Full Body Humanoid', 'nova_v2.fbx'),
    ('Pixel - Stylized', 'Stylized Cartoon',   'pixel_v1.fbx'),
    ('Rexi - Realistic', 'Photorealistic',      'rexi_pro.fbx');

INSERT INTO dance_videos (title, fps, codec, uploader_id) VALUES
    ('Hip Hop Freestyle #1',      30.0, 'H.264', 2),
    ('Ballet Routine - Swan Lake',24.0, 'H.265', 2),
    ('Street Dance Battle',       60.0, 'H.264', 3),
    ('Contemporary Flow',         30.0, 'H.264', 3),
    ('Breaking Showcase',         30.0, 'H.264', 1);

INSERT INTO motion_styles (style_name, description) VALUES
    ('Hip Hop',      'Urban street dance with sharp, rhythmic movements'),
    ('Ballet',       'Classical dance with graceful, precise technique'),
    ('Contemporary', 'Modern fusion combining multiple dance styles'),
    ('Street',       'Freestyle urban and breaking movements'),
    ('Jazz',         'Energetic dance with syncopated rhythms');

INSERT INTO render_tasks (video_id, avatar_id, status, progress_percent) VALUES
    (1, 1, 'Completed',  100),
    (1, 2, 'Processing',  65),
    (2, 3, 'Completed',  100),
    (3, 1, 'Pending',      0),
    (4, 2, 'Pending',      0),
    (5, 3, 'Processing',  30);

INSERT INTO video_style_tags (video_id, style_id) VALUES
    (1, 1), (2, 2), (3, 1), (3, 4), (4, 3), (5, 4), (5, 1);
