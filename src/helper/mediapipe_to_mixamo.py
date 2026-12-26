import json
import cv2
import glm
import mediapipe as mp
import math
import os
import tempfile
import sys
import traceback
from pathlib import Path
import numpy as np
from PIL import Image
import yt_dlp
# Importing this package registers yt-dlp's built-in Node provider. PyInstaller
# can otherwise omit this registration-only module from the frozen build.
import yt_dlp.extractor.youtube.jsc  # noqa: F401
from helper.mixamo import Mixamo, mixamo_role_from_name
from helper.model_node import ModelNode, build_retarget_tree, parent_transform_for, CachedPoseRetargeter
from helper.youtube_runtime import get_bundled_node_path
from helper.pose_constraints import constrain_body
from helper.hand_tracking import HandTracker, FingerRetargeter, serialize_hands

def get_3d_len(left):
    return math.sqrt((left["x"])**2 + (left["y"])**2 + (left["z"])**2)

def set_axes(ax, azim=10, elev=10, xrange=1.0, yrange=1.0, zrange=1.0):
    ax.set_xlabel("Z")
    ax.set_ylabel("X")
    ax.set_zlabel("Y")
    ax.set_title('Vector')
    if xrange > 0.0:
        ax.set_xlim(-xrange, xrange)
        ax.set_ylim(-yrange, yrange)
        ax.set_zlim(-zrange, zrange)
    ax.view_init(elev=elev, azim=azim)
    
def get_dot(vec_list, group_lists):
    dots = []
    for group_list in group_lists:
        dot_group = {
            'x': [],
            'y': [],
            'z': []
        }
        for idx in group_list:
            dot_group['x'].append(vec_list[idx][2])
            dot_group['y'].append(vec_list[idx][0])
            dot_group['z'].append(vec_list[idx][1])
        dots.append(dot_group)
    return dots
  
def draw_list2(fig, vec_list=[], group_lists=[[]], azim=10, range=1.0):
    import matplotlib.pyplot as plt
    ax1 = plt.axes(projection='3d')
    set_axes(ax1, elev=10, azim=azim, xrange=range, yrange=range, zrange=range)
    dots = get_dot(vec_list, group_lists)
    for dot in dots:
        ax1.plot(dot['x'], dot['y'], dot['z'], marker='o')
    
    fig.canvas.draw()

def find_bones(bones, name):
    for bone in bones:
        if bone["name"] == name:
            return bone
    return None    

def find_hips(pixel3d_json):
    if mixamo_role_from_name(pixel3d_json.get("name", "")) == Mixamo.Hips.name:
        return [True, pixel3d_json]
    for child in pixel3d_json.get("child", []):
        found, node = find_hips(child)
        if found:
            return [True, node]
    return [False, None]


def find_pixel3d_json(pixel3d_json, name):
    if pixel3d_json["name"] == name:
        return [True, pixel3d_json]
    else:
        for child in pixel3d_json["child"]:
            is_find, result = find_pixel3d_json(child, name)
            if is_find:
                return [is_find, result]
        return [False, None]


class GifCapture:
    """Small VideoCapture-compatible reader for GIFs and still PNG images."""

    def __init__(self, path):
        self.image = Image.open(path)
        self.frame_count = int(getattr(self.image, "n_frames", 1))
        duration_total_ms = 0
        for frame_index in range(self.frame_count):
            self.image.seek(frame_index)
            duration_total_ms += max(1, int(self.image.info.get("duration", 100) or 100))
        self.image.seek(0)
        average_duration_ms = duration_total_ms / max(1, self.frame_count)
        self.fps = 1000.0 / max(1.0, average_duration_ms)
        self.index = 0
        self.opened = True
        self.width, self.height = self.image.size

    def isOpened(self):
        return self.opened

    def get(self, property_id):
        if property_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self.width)
        if property_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self.height)
        if property_id == cv2.CAP_PROP_FPS:
            return self.fps
        return 0.0

    def read(self):
        if not self.opened or self.index >= self.frame_count:
            return False, None
        self.image.seek(self.index)
        rgba = self.image.convert("RGBA")
        white_background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        rgb = np.asarray(Image.alpha_composite(white_background, rgba).convert("RGB"))
        frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        self.index += 1
        return True, frame

    def release(self):
        if self.opened:
            self.image.close()
            self.opened = False
def get_name_idx_map():    
    mediapipe_names = [
    "nose", 
    "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner", "right_eye", "right_eye_outer", "left_ear", "right_ear", "mouth_left", "mouth_right", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_pinky", "right_pinky", "left_index", "right_index", "left_thumb", "right_thumb", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel", "right_heel", "left_foot_index", "right_foot_index"]

    name_idx_map = {}
    for idx in range(0, len(mediapipe_names)):
        name_idx_map[mediapipe_names[idx]] = idx
    return name_idx_map

def get_mixamo_names():
    return [
        ['Hips', 0, -1],  # left hip <->right hip
        ['Spine', 1, 0],
        ['Spine1', 2, 1],
        ['Spine2', 3, 2],

        ['Neck', 4, 3],  # left_shoulder <-> right_shoulder
        ['Head', 5, 4],  # left_ear <-> right_ear

        ['LeftArm', 6, 3, "left_shoulder"],
        ['LeftForeArm', 7, 6, "left_elbow"],
        ['LeftHand', 8, 7, "left_wrist"],
        ['LeftHandThumb1', 9, 8, "left_thumb"],
        ['LeftHandIndex1', 10, 8, "left_index"],
        ['LeftHandPinky1', 11, 8, "left_pinky"],

        ['RightArm', 12, 3, "right_shoulder"],
        ['RightForeArm', 13, 12, "right_elbow"],
        ['RightHand', 14, 13, "right_wrist"],
        ['RightHandThumb1', 15, 14, "right_thumb"],
        ['RightHandIndex1', 16, 14, "right_index"],
        ['RightHandPinky1', 17, 14, "right_pinky"],

        ['LeftUpLeg', 18, 0, "left_hip"],
        ['LeftLeg', 19, 18, "left_knee"],
        ['LeftFoot', 20, 19, "left_ankle"],
        ['LeftToeBase', 21, 20, "left_foot_index"],

        ['RightUpLeg', 22, 0, "right_hip"],
        ['RightLeg', 23, 22, "right_knee"],
        ['RightFoot', 24, 23, "right_ankle"],
        ['RightToeBase', 25, 24, "right_foot_index"]
    ]

def get_mixamo_name_idx_map():
    mixamo_names = get_mixamo_names()
    mixamo_name_idx_map = {}
    for name in mixamo_names:
        mixamo_name_idx_map[name[0]] = name[1]
    return mixamo_name_idx_map

def get_mixamo_name_mediapipe_name_map():
    mixamo_name_mediapipe_name_map = {}
    mixamo_names = get_mixamo_names()
    for idx in range(6, len(mixamo_names)):
        mixamo_name_mediapipe_name_map[mixamo_names[idx]
                                       [0]] = mixamo_names[idx][3]
    return mixamo_name_mediapipe_name_map

##################################################################################################################################################################################
class MediapipeManager():
    def __init__(self, model_complexity=1, min_detection_confidence=0.5):
        # PoseLandmarker is the supported MediaPipe Tasks API and works on
        # Python 3.13. The numeric IDs match MediaPipe's 33-landmark layout.
        class PoseLandmark:
            LEFT_EAR = 7
            RIGHT_EAR = 8
            LEFT_SHOULDER = 11
            RIGHT_SHOULDER = 12
            LEFT_ELBOW = 13
            RIGHT_ELBOW = 14
            LEFT_WRIST = 15
            RIGHT_WRIST = 16
            LEFT_HIP = 23
            RIGHT_HIP = 24
            LEFT_KNEE = 25
            RIGHT_KNEE = 26
            LEFT_ANKLE = 27
            RIGHT_ANKLE = 28
            LEFT_FOOT_INDEX = 31
            RIGHT_FOOT_INDEX = 32

        self.mp_pose = type("PoseConstants", (), {"PoseLandmark": PoseLandmark})
        self.pose_dict = dict()
        self.last_timestamps = {}
        self.key = ""
        self.set_key(model_complexity=model_complexity, min_detection_confidence=min_detection_confidence)
        self.is_hips_move = False
        self.min_visibility = 0.5
        self.max_frame_num = 5000
        self.frame_stride = 1
        self.is_show_result = False
        self.enable_hands = True
        self.hand_tracker = None
        self.last_hands = {}
        self.hand_interval_ms = 0
        self.last_hand_timestamp = None
    
    def set_key(self, model_complexity = 1, static_image_mode = False, min_detection_confidence = 0.5):
        self.config = (model_complexity, static_image_mode, min_detection_confidence)
        self.key =  str(model_complexity) +' '+ str(min_detection_confidence)+' ' + str(static_image_mode)
        if self.key not in self.pose_dict:
            model_names = {
                0: "pose_landmarker_lite.task",
                1: "pose_landmarker_full.task",
                2: "pose_landmarker_heavy.task",
            }
            model_name = model_names.get(int(model_complexity), model_names[1])
            if getattr(sys, "frozen", False):
                model_path = Path(sys._MEIPASS) / "models" / model_name
            else:
                model_path = Path(__file__).resolve().parents[1] / "models" / model_name
            if not model_path.is_file():
                raise FileNotFoundError(f"MediaPipe pose model was not packaged: {model_path}")

            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            options = vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.VIDEO,
                min_pose_detection_confidence=float(min_detection_confidence),
                min_pose_presence_confidence=float(min_detection_confidence),
                min_tracking_confidence=0.5,
                num_poses=1,
            )
            self.pose_dict[self.key] = vision.PoseLandmarker.create_from_options(options)
    
    def get_pose(self):
        return self.pose_dict[self.key]

    def detect(self, image_rgb, timestamp_ms):
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        timestamp_ms = max(timestamp_ms, self.last_timestamps.get(self.key, -1) + 1)
        self.last_timestamps[self.key] = timestamp_ms
        result = self.get_pose().detect_for_video(image, timestamp_ms)
        if self.enable_hands:
            if self.hand_tracker is None:
                base = Path(sys._MEIPASS) / "models" if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1] / "models"
                self.hand_tracker = HandTracker(base / "hand_landmarker.task")
            if (self.last_hand_timestamp is None or
                    timestamp_ms - self.last_hand_timestamp >= self.hand_interval_ms):
                self.last_hands = self.hand_tracker.detect(image_rgb, timestamp_ms, result)
                self.last_hand_timestamp = timestamp_ms
        else:
            self.last_hands = {}
        return result

    def begin_clip(self):
        self.last_hand_timestamp = None
        self.last_hands = {}
        if self.hand_tracker is not None:
            self.hand_tracker.close()
            self.hand_tracker = None
        if self.key in self.last_timestamps:
            self.pose_dict.pop(self.key).close()
            self.last_timestamps.pop(self.key, None)
            self.set_key(*self.config)

    def close(self):
        if self.hand_tracker is not None:
            self.hand_tracker.close()
            self.hand_tracker = None
        for pose in self.pose_dict.values():
            pose.close()
        self.pose_dict.clear()
        self.last_timestamps.clear()

def mediapipe_to_mixamo(mp_manager,
                        mixamo_bindingpose_path, 
                        video_path):
    temporary_video_dir = None
    cap = None
    try:
        mp_manager.begin_clip()
        video_path = str(video_path)
        video_name = os.path.basename(video_path)
        if video_path.lower().startswith(("http://", "https://")):
            # Pose extraction only needs picture frames, so yt-dlp is asked
            # for a video-only format and never fetches the soundtrack.
            node_path = get_bundled_node_path()
            if not node_path:
                raise RuntimeError(
                    "YouTube conversion needs the MP2MM JavaScript runtime. "
                    "Reinstall the latest MP2MM package, which includes Node.js."
                )
            temporary_video_dir = tempfile.TemporaryDirectory(prefix="capture_video_")
            output_template = os.path.join(temporary_video_dir.name, "%(id)s.%(ext)s")
            options = {
                "format": "bestvideo[ext=mp4]/bestvideo",
                "outtmpl": output_template,
                "noplaylist": True,
                "quiet": True,
                "no_warnings": True,
                "js_runtimes": {"node": {"path": node_path}},
            }
            with yt_dlp.YoutubeDL(options) as downloader:
                info = downloader.extract_info(video_path, download=True)
                downloaded_path = downloader.prepare_filename(info)
            if not os.path.isfile(downloaded_path):
                raise RuntimeError("yt-dlp did not create a video file for this URL.")
            video_name = info.get("title") or os.path.basename(downloaded_path)
            video_path = downloaded_path

        if Path(video_path).suffix.lower() in {".gif", ".png"}:
            cap = GifCapture(video_path)
        else:
            cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError("The selected GIF/video could not be opened. Try another video format.")

        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            fps = 30.0
        anim_result_json = {
            "fileName": video_name,
            "duration": 0,
            "width": cap.get(cv2.CAP_PROP_FRAME_WIDTH),
            "height": cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
            "ticksPerSecond": max(1, round(fps)),
            "transformSpace": "localDelta",
            "frames": [],
        }

        mm_name_idx_map = get_mixamo_name_idx_map()
        with open(mixamo_bindingpose_path, encoding="utf-8") as model_file:
            mixamo_json = json.load(model_file)
        is_find, hip_node = find_hips(mixamo_json["node"])
        if not is_find:
            raise ValueError("The selected JSON has no Mixamo Hips bone. Choose a rigged model binding-pose JSON.")

        root_node = ModelNode()
        parent_transform = parent_transform_for(mixamo_json['node'], hip_node)
        root_node.set_mixamo(hip_node, mm_name_idx_map, parent_transform)
        if not root_node.find_child(Mixamo.Spine.name) or not root_node.find_child(Mixamo.LeftUpLeg.name):
            retarget_root = build_retarget_tree(mixamo_json["node"])
            if retarget_root is None:
                raise ValueError("Cannot map the model skeleton. Check the model's hip and limb bone names.")
            root_node = ModelNode()
            root_node.set_mixamo(retarget_root, mm_name_idx_map)
        if not root_node.find_child(Mixamo.Spine.name) or not root_node.find_child(Mixamo.LeftUpLeg.name):
            raise ValueError("The model needs recognizable spine and left hip joints for pose conversion.")
        # Retain the model's actual bind transforms for retargeting.

        mediapipe_to_mixamo2(   mp_manager, 
                                anim_result_json, 
                                cap, 
                                mixamo_json,
                                root_node)
        if not anim_result_json["frames"]:
            raise ValueError("No body pose was detected. Check that the video shows a visible person.")
        # A still image has one key at time zero. Give the clip a nonzero
        # duration so the editor's timeline can display and select it.
        anim_result_json["duration"] = max(1, anim_result_json["frames"][-1]["time"] + 1)
        return [True, anim_result_json]
    except Exception as error:
        if video_path.lower().startswith(("http://", "https://")):
            try:
                diagnostic_dir = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path.cwd()
                (diagnostic_dir / "capture-youtube-error.log").write_text(
                    traceback.format_exc(), encoding="utf-8"
                )
            except OSError:
                pass
        return [False, str(error)]
    finally:
        if cap is not None and cap.isOpened():
            cap.release()
        if temporary_video_dir is not None:
            temporary_video_dir.cleanup()



        

def mediapipe_to_mixamo2(mp_manager,
                         anim_result_json, 
                         cap, 
                         mixamo_bindingpose_json, 
                         mixamo_bindingpose_root_node):
    # init dicts
    mp_name_idx_map = get_name_idx_map()
    mm_mp_map = get_mixamo_name_mediapipe_name_map()
    mm_name_idx_map  = get_mixamo_name_idx_map()
    mp_idx_mm_idx_map = dict()
    for mm_name in mm_mp_map.keys():
        mp_name = mm_mp_map[mm_name]
        mp_idx = mp_name_idx_map[mp_name]
        mm_idx = mm_name_idx_map[mm_name]
        mp_idx_mm_idx_map[mp_idx] = mm_idx
    
    left_leg = mixamo_bindingpose_root_node.find_child(Mixamo.LeftUpLeg.name)
    hip_transform = mixamo_bindingpose_root_node.get_transform()
    hip_origin = hip_transform * glm.vec3(0)
    leg_origin = hip_transform * left_leg.get_transform() * glm.vec3(0)
    model_scale = max(1e-6, glm.distance(hip_origin, leg_origin) * 2.0)
    origin = None
    factor = 1.0
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 0:
        fps = 30.0

    frame_num = -1
    retarget = CachedPoseRetargeter(mixamo_bindingpose_root_node, mixamo_bindingpose_json["node"])
    fingers = FingerRetargeter(mixamo_bindingpose_json["node"]) if mp_manager.enable_hands else None
    if fingers:
        anim_result_json["handLandmarkSpace"] = "handRelativeMetersYUpZForward"
        anim_result_json["mappedFingerBones"] = fingers.finger_bone_count
    
    # init mediapipe
    try:
        max_frame_num = mp_manager.max_frame_num
        is_show_result = mp_manager.is_show_result 
        min_visibility = mp_manager.min_visibility
        is_hips_move    = mp_manager.is_hips_move
        while cap.isOpened():

                if frame_num + 1 >= max_frame_num:
                    break
                success, cap_image = cap.read()
                frame_num += 1
                if not success or max_frame_num < frame_num :
                    break
                if frame_num % max(1, getattr(mp_manager, "frame_stride", 1)):
                    continue
                height1, width1, _ = cap_image.shape
                if height1 > 640:
                    cap_image = cv2.resize(cap_image, (max(1, int(width1 * (640 / height1))), 640), interpolation=cv2.INTER_AREA)
                height2, width2, _ = cap_image.shape
                height = height2
                width = width2
                frame_timestamp_ms = int(round(frame_num * 1000.0 / fps)) if fps > 0 else frame_num * 33
                cap_image, glm_list, visibility_list, hip2d_left, hip2d_right = detect_pose_to_glm_pose(
                    mp_manager, cap_image, mp_idx_mm_idx_map, frame_timestamp_ms)
                if glm_list[0] is not None or (fingers and mp_manager.last_hands):
                    constrain_body(glm_list)
                    bones_json = {
                       "time": frame_num,
                       "bones": []
                    } 
                    if glm_list[0] is not None:
                        mixamo_bindingpose_root_node.calc_animation(glm_list, mm_name_idx_map, hand_landmarks=mp_manager.last_hands)
                    world_offset = glm.vec3(0)
                    if is_hips_move and glm_list[0] is not None:
                        left = glm.vec3(hip2d_left.x * width, hip2d_left.y * height, hip2d_left.z * width)
                        right = glm.vec3(hip2d_right.x * width, hip2d_right.y * height, hip2d_right.z * width)
                        center = avg_vec3(left, right)
                        if origin is None:
                            origin = center
                            factor = model_scale / max(glm.distance(left, right), 1e-6)
                        else:
                            displacement = (center - origin) * factor
                            world_offset = glm.vec3(displacement.x, -displacement.y, -displacement.z)
                    bones_json["bones"] = retarget(world_offset) if glm_list[0] is not None else []
                    if fingers:
                        fingers.apply(bones_json["bones"], mp_manager.last_hands)
                        if mp_manager.last_hands:
                            bones_json["hands"] = serialize_hands(mp_manager.last_hands)
                    if bones_json["bones"] or bones_json.get("hands"):
                        anim_result_json["frames"].append(bones_json)
                if frame_num % 30 == 0 and getattr(mp_manager, "progress", None):
                    mp_manager.progress(frame_num + 1)
                if is_show_result:
                    cv2.imshow('MediaPipe pose', cap_image)
                    if cv2.waitKey(1) & 0xFF == 27:
                        break
        cap.release()
        # plt.close(fig)
        cv2.destroyAllWindows()    

    except Exception:
        if cap.isOpened():
            cap.release()
            cv2.destroyAllWindows()
        raise
        

def detect_pose_to_glm_pose(mp_manager, image, mp_idx_mm_idx_map, timestamp_ms=0):
    # Create a copy of the input image.
    output_image = image.copy() if mp_manager.is_show_result else image
    
    image.flags.writeable = False

    # Convert the image from BGR into RGB format.
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Perform the Pose Detection.
    results = mp_manager.detect(image_rgb, timestamp_ms)
    
    image.flags.writeable = True

    # Initialize a list to store the detected landmarks.
    glm_list = [None]*26
    visibility_list = [None]*26
    hip2d_left, hip2d_right = glm.vec3(0.0, 0.0, 0.0), glm.vec3(0.0, 0.0, 0.0)

    if results.pose_world_landmarks:
        landmark = results.pose_world_landmarks[0]

        def world_point(point):
            return glm.vec3(point.x, -point.y, -point.z)
        glm_list[Mixamo.Hips] = (world_point(landmark[mp_manager.mp_pose.PoseLandmark.LEFT_HIP]) + world_point(landmark[mp_manager.mp_pose.PoseLandmark.RIGHT_HIP])) * 0.5
        visibility_list[Mixamo.Hips] = (landmark[mp_manager.mp_pose.PoseLandmark.LEFT_HIP].visibility +  landmark[mp_manager.mp_pose.PoseLandmark.RIGHT_HIP].visibility)*0.5
        glm_list[Mixamo.Neck] = (world_point(landmark[mp_manager.mp_pose.PoseLandmark.LEFT_SHOULDER]) + world_point(landmark[mp_manager.mp_pose.PoseLandmark.RIGHT_SHOULDER])) * 0.5
        visibility_list[Mixamo.Neck] = (landmark[mp_manager.mp_pose.PoseLandmark.LEFT_SHOULDER].visibility +  landmark[mp_manager.mp_pose.PoseLandmark.RIGHT_SHOULDER].visibility)*0.5
        glm_list[Mixamo.Spine1] = avg_vec3(glm_list[Mixamo.Hips], glm_list[Mixamo.Neck])
        visibility_list[Mixamo.Spine1] = (visibility_list[Mixamo.Hips] + visibility_list[Mixamo.Neck])*0.5
        glm_list[Mixamo.Spine] = avg_vec3(glm_list[Mixamo.Hips], glm_list[Mixamo.Spine1])
        visibility_list[Mixamo.Spine] = (visibility_list[Mixamo.Hips] + visibility_list[Mixamo.Spine1])*0.5
        glm_list[Mixamo.Spine2] = avg_vec3(glm_list[Mixamo.Spine1], glm_list[Mixamo.Neck])
        visibility_list[Mixamo.Spine2] = (visibility_list[Mixamo.Spine1] + visibility_list[Mixamo.Neck])*0.5
        glm_list[Mixamo.Head] = (world_point(landmark[mp_manager.mp_pose.PoseLandmark.LEFT_EAR]) + world_point(landmark[mp_manager.mp_pose.PoseLandmark.RIGHT_EAR])) * 0.5
        visibility_list[Mixamo.Head] = (landmark[mp_manager.mp_pose.PoseLandmark.LEFT_EAR].visibility +  landmark[mp_manager.mp_pose.PoseLandmark.RIGHT_EAR].visibility)*0.5
        
        # All landmarks, including hips and synthesized spine joints, must
        # share the same coordinate system before directions are calculated.
        for mp_idx in mp_idx_mm_idx_map.keys():
            mm_idx = mp_idx_mm_idx_map[mp_idx]
            glm_list[mm_idx] = glm.vec3(landmark[mp_idx].x, -landmark[mp_idx].y, -landmark[mp_idx].z)
            visibility_list[mm_idx] = landmark[mp_idx].visibility

    # calculate hips2d
    if results.pose_landmarks:
        landmark = results.pose_landmarks[0]
        hip2d_left.x = landmark[mp_manager.mp_pose.PoseLandmark.LEFT_HIP].x
        hip2d_left.y = landmark[mp_manager.mp_pose.PoseLandmark.LEFT_HIP].y
        hip2d_left.z = landmark[mp_manager.mp_pose.PoseLandmark.LEFT_HIP].z
        hip2d_right = glm.vec3(landmark[mp_manager.mp_pose.PoseLandmark.RIGHT_HIP].x,landmark[mp_manager.mp_pose.PoseLandmark.RIGHT_HIP].y,landmark[mp_manager.mp_pose.PoseLandmark.RIGHT_HIP].z)

        connections = (
            (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
            (9, 10), (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
            (17, 19), (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
            (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (27, 29), (27, 31),
            (29, 31), (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
        )
        for start, end in connections if mp_manager.is_show_result else ():
            a, b = landmark[start], landmark[end]
            point_a = (int(a.x * output_image.shape[1]), int(a.y * output_image.shape[0]))
            point_b = (int(b.x * output_image.shape[1]), int(b.y * output_image.shape[0]))
            cv2.line(output_image, point_a, point_b, (0, 255, 0), 2, cv2.LINE_AA)
        for point in landmark if mp_manager.is_show_result else ():
            location = (int(point.x * output_image.shape[1]), int(point.y * output_image.shape[0]))
            cv2.circle(output_image, location, 3, (0, 128, 255), -1, cv2.LINE_AA)

    return output_image, glm_list, visibility_list, hip2d_left, hip2d_right

def avg_vec3(v1, v2):
    v3 = glm.vec3((v1.x + v2.x)* 0.5, 
                 (v1.y + v2.y)* 0.5, 
                 (v1.z + v2.z)* 0.5)
    return v3

def set_hips_position(hips_bone_json, origin_hips, current_hips, factor):
    x = (current_hips.x - origin_hips.x)* factor
    y = (current_hips.y - origin_hips.y) * factor
    z = (current_hips.z - origin_hips.z) * factor
    hips_bone_json["x"] = x
    hips_bone_json["y"] = -y
    hips_bone_json["z"] = z
