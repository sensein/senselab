# `video.body_pose`

The rows given, with the place of each named point of the body and the model's score for it.

**Helps answer:** [What is in the video, and when do events happen?](../questions/events-in-video/index.html)

**Used for:** Following how a person moves, sits, or holds the arms, as series over time.

<div class="glance" markdown="1">

- **Runs on:** CPU
- **Default model:** `https://www.kaggle.com/api/v1/models/google/movenet/TfLite/singlepose-thunder-tflite-float16/1/download/4.tflite`, Apache-2.0, no sign-up; commercial use: yes
- **Refused until you allow it:** `Tau-J/RTMPose` ([why and how](../concepts.html#licenses))
- **Tried on:** [recordings of many kinds](../runs_on.html#runs-video-body-pose)

</div>

## What you get

### `poses` (Intervals)

- **Units:** `start_ns`/`end_ns`, integer nanoseconds on the video's clock; places in pixels of the upright frame; scores without a unit; the `_world_` columns of `mediapipe` in meters from the middle of the hips.
- **Time resolution:** The rows given, in their order, each measured in the first frame that starts in it.
- **Stored as:** `start_ns` (ns), `end_ns` (ns), `time_step_ns` (ns)

<details markdown="1">
<summary>232 columns from the <code>mediapipe</code> backend, with their units</summary>

| Column | Unit |
|---|---|
| `pose_score` | 1 |
| `nose_x` | px |
| `nose_y` | px |
| `nose_score` | 1 |
| `nose_presence` | 1 |
| `nose_world_x` | m |
| `nose_world_y` | m |
| `nose_world_z` | m |
| `left_eye_inner_x` | px |
| `left_eye_inner_y` | px |
| `left_eye_inner_score` | 1 |
| `left_eye_inner_presence` | 1 |
| `left_eye_inner_world_x` | m |
| `left_eye_inner_world_y` | m |
| `left_eye_inner_world_z` | m |
| `left_eye_x` | px |
| `left_eye_y` | px |
| `left_eye_score` | 1 |
| `left_eye_presence` | 1 |
| `left_eye_world_x` | m |
| `left_eye_world_y` | m |
| `left_eye_world_z` | m |
| `left_eye_outer_x` | px |
| `left_eye_outer_y` | px |
| `left_eye_outer_score` | 1 |
| `left_eye_outer_presence` | 1 |
| `left_eye_outer_world_x` | m |
| `left_eye_outer_world_y` | m |
| `left_eye_outer_world_z` | m |
| `right_eye_inner_x` | px |
| `right_eye_inner_y` | px |
| `right_eye_inner_score` | 1 |
| `right_eye_inner_presence` | 1 |
| `right_eye_inner_world_x` | m |
| `right_eye_inner_world_y` | m |
| `right_eye_inner_world_z` | m |
| `right_eye_x` | px |
| `right_eye_y` | px |
| `right_eye_score` | 1 |
| `right_eye_presence` | 1 |
| `right_eye_world_x` | m |
| `right_eye_world_y` | m |
| `right_eye_world_z` | m |
| `right_eye_outer_x` | px |
| `right_eye_outer_y` | px |
| `right_eye_outer_score` | 1 |
| `right_eye_outer_presence` | 1 |
| `right_eye_outer_world_x` | m |
| `right_eye_outer_world_y` | m |
| `right_eye_outer_world_z` | m |
| `left_ear_x` | px |
| `left_ear_y` | px |
| `left_ear_score` | 1 |
| `left_ear_presence` | 1 |
| `left_ear_world_x` | m |
| `left_ear_world_y` | m |
| `left_ear_world_z` | m |
| `right_ear_x` | px |
| `right_ear_y` | px |
| `right_ear_score` | 1 |
| `right_ear_presence` | 1 |
| `right_ear_world_x` | m |
| `right_ear_world_y` | m |
| `right_ear_world_z` | m |
| `mouth_left_x` | px |
| `mouth_left_y` | px |
| `mouth_left_score` | 1 |
| `mouth_left_presence` | 1 |
| `mouth_left_world_x` | m |
| `mouth_left_world_y` | m |
| `mouth_left_world_z` | m |
| `mouth_right_x` | px |
| `mouth_right_y` | px |
| `mouth_right_score` | 1 |
| `mouth_right_presence` | 1 |
| `mouth_right_world_x` | m |
| `mouth_right_world_y` | m |
| `mouth_right_world_z` | m |
| `left_shoulder_x` | px |
| `left_shoulder_y` | px |
| `left_shoulder_score` | 1 |
| `left_shoulder_presence` | 1 |
| `left_shoulder_world_x` | m |
| `left_shoulder_world_y` | m |
| `left_shoulder_world_z` | m |
| `right_shoulder_x` | px |
| `right_shoulder_y` | px |
| `right_shoulder_score` | 1 |
| `right_shoulder_presence` | 1 |
| `right_shoulder_world_x` | m |
| `right_shoulder_world_y` | m |
| `right_shoulder_world_z` | m |
| `left_elbow_x` | px |
| `left_elbow_y` | px |
| `left_elbow_score` | 1 |
| `left_elbow_presence` | 1 |
| `left_elbow_world_x` | m |
| `left_elbow_world_y` | m |
| `left_elbow_world_z` | m |
| `right_elbow_x` | px |
| `right_elbow_y` | px |
| `right_elbow_score` | 1 |
| `right_elbow_presence` | 1 |
| `right_elbow_world_x` | m |
| `right_elbow_world_y` | m |
| `right_elbow_world_z` | m |
| `left_wrist_x` | px |
| `left_wrist_y` | px |
| `left_wrist_score` | 1 |
| `left_wrist_presence` | 1 |
| `left_wrist_world_x` | m |
| `left_wrist_world_y` | m |
| `left_wrist_world_z` | m |
| `right_wrist_x` | px |
| `right_wrist_y` | px |
| `right_wrist_score` | 1 |
| `right_wrist_presence` | 1 |
| `right_wrist_world_x` | m |
| `right_wrist_world_y` | m |
| `right_wrist_world_z` | m |
| `left_pinky_x` | px |
| `left_pinky_y` | px |
| `left_pinky_score` | 1 |
| `left_pinky_presence` | 1 |
| `left_pinky_world_x` | m |
| `left_pinky_world_y` | m |
| `left_pinky_world_z` | m |
| `right_pinky_x` | px |
| `right_pinky_y` | px |
| `right_pinky_score` | 1 |
| `right_pinky_presence` | 1 |
| `right_pinky_world_x` | m |
| `right_pinky_world_y` | m |
| `right_pinky_world_z` | m |
| `left_index_x` | px |
| `left_index_y` | px |
| `left_index_score` | 1 |
| `left_index_presence` | 1 |
| `left_index_world_x` | m |
| `left_index_world_y` | m |
| `left_index_world_z` | m |
| `right_index_x` | px |
| `right_index_y` | px |
| `right_index_score` | 1 |
| `right_index_presence` | 1 |
| `right_index_world_x` | m |
| `right_index_world_y` | m |
| `right_index_world_z` | m |
| `left_thumb_x` | px |
| `left_thumb_y` | px |
| `left_thumb_score` | 1 |
| `left_thumb_presence` | 1 |
| `left_thumb_world_x` | m |
| `left_thumb_world_y` | m |
| `left_thumb_world_z` | m |
| `right_thumb_x` | px |
| `right_thumb_y` | px |
| `right_thumb_score` | 1 |
| `right_thumb_presence` | 1 |
| `right_thumb_world_x` | m |
| `right_thumb_world_y` | m |
| `right_thumb_world_z` | m |
| `left_hip_x` | px |
| `left_hip_y` | px |
| `left_hip_score` | 1 |
| `left_hip_presence` | 1 |
| `left_hip_world_x` | m |
| `left_hip_world_y` | m |
| `left_hip_world_z` | m |
| `right_hip_x` | px |
| `right_hip_y` | px |
| `right_hip_score` | 1 |
| `right_hip_presence` | 1 |
| `right_hip_world_x` | m |
| `right_hip_world_y` | m |
| `right_hip_world_z` | m |
| `left_knee_x` | px |
| `left_knee_y` | px |
| `left_knee_score` | 1 |
| `left_knee_presence` | 1 |
| `left_knee_world_x` | m |
| `left_knee_world_y` | m |
| `left_knee_world_z` | m |
| `right_knee_x` | px |
| `right_knee_y` | px |
| `right_knee_score` | 1 |
| `right_knee_presence` | 1 |
| `right_knee_world_x` | m |
| `right_knee_world_y` | m |
| `right_knee_world_z` | m |
| `left_ankle_x` | px |
| `left_ankle_y` | px |
| `left_ankle_score` | 1 |
| `left_ankle_presence` | 1 |
| `left_ankle_world_x` | m |
| `left_ankle_world_y` | m |
| `left_ankle_world_z` | m |
| `right_ankle_x` | px |
| `right_ankle_y` | px |
| `right_ankle_score` | 1 |
| `right_ankle_presence` | 1 |
| `right_ankle_world_x` | m |
| `right_ankle_world_y` | m |
| `right_ankle_world_z` | m |
| `left_heel_x` | px |
| `left_heel_y` | px |
| `left_heel_score` | 1 |
| `left_heel_presence` | 1 |
| `left_heel_world_x` | m |
| `left_heel_world_y` | m |
| `left_heel_world_z` | m |
| `right_heel_x` | px |
| `right_heel_y` | px |
| `right_heel_score` | 1 |
| `right_heel_presence` | 1 |
| `right_heel_world_x` | m |
| `right_heel_world_y` | m |
| `right_heel_world_z` | m |
| `left_foot_index_x` | px |
| `left_foot_index_y` | px |
| `left_foot_index_score` | 1 |
| `left_foot_index_presence` | 1 |
| `left_foot_index_world_x` | m |
| `left_foot_index_world_y` | m |
| `left_foot_index_world_z` | m |
| `right_foot_index_x` | px |
| `right_foot_index_y` | px |
| `right_foot_index_score` | 1 |
| `right_foot_index_presence` | 1 |
| `right_foot_index_world_x` | m |
| `right_foot_index_world_y` | m |
| `right_foot_index_world_z` | m |

</details>

<details markdown="1">
<summary>51 columns from the <code>movenet</code> backend, with their units</summary>

| Column | Unit |
|---|---|
| `nose_x` | px |
| `nose_y` | px |
| `nose_score` | 1 |
| `left_eye_x` | px |
| `left_eye_y` | px |
| `left_eye_score` | 1 |
| `right_eye_x` | px |
| `right_eye_y` | px |
| `right_eye_score` | 1 |
| `left_ear_x` | px |
| `left_ear_y` | px |
| `left_ear_score` | 1 |
| `right_ear_x` | px |
| `right_ear_y` | px |
| `right_ear_score` | 1 |
| `left_shoulder_x` | px |
| `left_shoulder_y` | px |
| `left_shoulder_score` | 1 |
| `right_shoulder_x` | px |
| `right_shoulder_y` | px |
| `right_shoulder_score` | 1 |
| `left_elbow_x` | px |
| `left_elbow_y` | px |
| `left_elbow_score` | 1 |
| `right_elbow_x` | px |
| `right_elbow_y` | px |
| `right_elbow_score` | 1 |
| `left_wrist_x` | px |
| `left_wrist_y` | px |
| `left_wrist_score` | 1 |
| `right_wrist_x` | px |
| `right_wrist_y` | px |
| `right_wrist_score` | 1 |
| `left_hip_x` | px |
| `left_hip_y` | px |
| `left_hip_score` | 1 |
| `right_hip_x` | px |
| `right_hip_y` | px |
| `right_hip_score` | 1 |
| `left_knee_x` | px |
| `left_knee_y` | px |
| `left_knee_score` | 1 |
| `right_knee_x` | px |
| `right_knee_y` | px |
| `right_knee_score` | 1 |
| `left_ankle_x` | px |
| `left_ankle_y` | px |
| `left_ankle_score` | 1 |
| `right_ankle_x` | px |
| `right_ankle_y` | px |
| `right_ankle_score` | 1 |

</details>

<details markdown="1">
<summary>399 columns from the <code>rtmw</code> backend, with their units</summary>

| Column | Unit |
|---|---|
| `nose_x` | px |
| `nose_y` | px |
| `nose_score` | 1 |
| `left_eye_x` | px |
| `left_eye_y` | px |
| `left_eye_score` | 1 |
| `right_eye_x` | px |
| `right_eye_y` | px |
| `right_eye_score` | 1 |
| `left_ear_x` | px |
| `left_ear_y` | px |
| `left_ear_score` | 1 |
| `right_ear_x` | px |
| `right_ear_y` | px |
| `right_ear_score` | 1 |
| `left_shoulder_x` | px |
| `left_shoulder_y` | px |
| `left_shoulder_score` | 1 |
| `right_shoulder_x` | px |
| `right_shoulder_y` | px |
| `right_shoulder_score` | 1 |
| `left_elbow_x` | px |
| `left_elbow_y` | px |
| `left_elbow_score` | 1 |
| `right_elbow_x` | px |
| `right_elbow_y` | px |
| `right_elbow_score` | 1 |
| `left_wrist_x` | px |
| `left_wrist_y` | px |
| `left_wrist_score` | 1 |
| `right_wrist_x` | px |
| `right_wrist_y` | px |
| `right_wrist_score` | 1 |
| `left_hip_x` | px |
| `left_hip_y` | px |
| `left_hip_score` | 1 |
| `right_hip_x` | px |
| `right_hip_y` | px |
| `right_hip_score` | 1 |
| `left_knee_x` | px |
| `left_knee_y` | px |
| `left_knee_score` | 1 |
| `right_knee_x` | px |
| `right_knee_y` | px |
| `right_knee_score` | 1 |
| `left_ankle_x` | px |
| `left_ankle_y` | px |
| `left_ankle_score` | 1 |
| `right_ankle_x` | px |
| `right_ankle_y` | px |
| `right_ankle_score` | 1 |
| `left_big_toe_x` | px |
| `left_big_toe_y` | px |
| `left_big_toe_score` | 1 |
| `left_small_toe_x` | px |
| `left_small_toe_y` | px |
| `left_small_toe_score` | 1 |
| `left_heel_x` | px |
| `left_heel_y` | px |
| `left_heel_score` | 1 |
| `right_big_toe_x` | px |
| `right_big_toe_y` | px |
| `right_big_toe_score` | 1 |
| `right_small_toe_x` | px |
| `right_small_toe_y` | px |
| `right_small_toe_score` | 1 |
| `right_heel_x` | px |
| `right_heel_y` | px |
| `right_heel_score` | 1 |
| `face_0_x` | px |
| `face_0_y` | px |
| `face_0_score` | 1 |
| `face_1_x` | px |
| `face_1_y` | px |
| `face_1_score` | 1 |
| `face_2_x` | px |
| `face_2_y` | px |
| `face_2_score` | 1 |
| `face_3_x` | px |
| `face_3_y` | px |
| `face_3_score` | 1 |
| `face_4_x` | px |
| `face_4_y` | px |
| `face_4_score` | 1 |
| `face_5_x` | px |
| `face_5_y` | px |
| `face_5_score` | 1 |
| `face_6_x` | px |
| `face_6_y` | px |
| `face_6_score` | 1 |
| `face_7_x` | px |
| `face_7_y` | px |
| `face_7_score` | 1 |
| `face_8_x` | px |
| `face_8_y` | px |
| `face_8_score` | 1 |
| `face_9_x` | px |
| `face_9_y` | px |
| `face_9_score` | 1 |
| `face_10_x` | px |
| `face_10_y` | px |
| `face_10_score` | 1 |
| `face_11_x` | px |
| `face_11_y` | px |
| `face_11_score` | 1 |
| `face_12_x` | px |
| `face_12_y` | px |
| `face_12_score` | 1 |
| `face_13_x` | px |
| `face_13_y` | px |
| `face_13_score` | 1 |
| `face_14_x` | px |
| `face_14_y` | px |
| `face_14_score` | 1 |
| `face_15_x` | px |
| `face_15_y` | px |
| `face_15_score` | 1 |
| `face_16_x` | px |
| `face_16_y` | px |
| `face_16_score` | 1 |
| `face_17_x` | px |
| `face_17_y` | px |
| `face_17_score` | 1 |
| `face_18_x` | px |
| `face_18_y` | px |
| `face_18_score` | 1 |
| `face_19_x` | px |
| `face_19_y` | px |
| `face_19_score` | 1 |
| `face_20_x` | px |
| `face_20_y` | px |
| `face_20_score` | 1 |
| `face_21_x` | px |
| `face_21_y` | px |
| `face_21_score` | 1 |
| `face_22_x` | px |
| `face_22_y` | px |
| `face_22_score` | 1 |
| `face_23_x` | px |
| `face_23_y` | px |
| `face_23_score` | 1 |
| `face_24_x` | px |
| `face_24_y` | px |
| `face_24_score` | 1 |
| `face_25_x` | px |
| `face_25_y` | px |
| `face_25_score` | 1 |
| `face_26_x` | px |
| `face_26_y` | px |
| `face_26_score` | 1 |
| `face_27_x` | px |
| `face_27_y` | px |
| `face_27_score` | 1 |
| `face_28_x` | px |
| `face_28_y` | px |
| `face_28_score` | 1 |
| `face_29_x` | px |
| `face_29_y` | px |
| `face_29_score` | 1 |
| `face_30_x` | px |
| `face_30_y` | px |
| `face_30_score` | 1 |
| `face_31_x` | px |
| `face_31_y` | px |
| `face_31_score` | 1 |
| `face_32_x` | px |
| `face_32_y` | px |
| `face_32_score` | 1 |
| `face_33_x` | px |
| `face_33_y` | px |
| `face_33_score` | 1 |
| `face_34_x` | px |
| `face_34_y` | px |
| `face_34_score` | 1 |
| `face_35_x` | px |
| `face_35_y` | px |
| `face_35_score` | 1 |
| `face_36_x` | px |
| `face_36_y` | px |
| `face_36_score` | 1 |
| `face_37_x` | px |
| `face_37_y` | px |
| `face_37_score` | 1 |
| `face_38_x` | px |
| `face_38_y` | px |
| `face_38_score` | 1 |
| `face_39_x` | px |
| `face_39_y` | px |
| `face_39_score` | 1 |
| `face_40_x` | px |
| `face_40_y` | px |
| `face_40_score` | 1 |
| `face_41_x` | px |
| `face_41_y` | px |
| `face_41_score` | 1 |
| `face_42_x` | px |
| `face_42_y` | px |
| `face_42_score` | 1 |
| `face_43_x` | px |
| `face_43_y` | px |
| `face_43_score` | 1 |
| `face_44_x` | px |
| `face_44_y` | px |
| `face_44_score` | 1 |
| `face_45_x` | px |
| `face_45_y` | px |
| `face_45_score` | 1 |
| `face_46_x` | px |
| `face_46_y` | px |
| `face_46_score` | 1 |
| `face_47_x` | px |
| `face_47_y` | px |
| `face_47_score` | 1 |
| `face_48_x` | px |
| `face_48_y` | px |
| `face_48_score` | 1 |
| `face_49_x` | px |
| `face_49_y` | px |
| `face_49_score` | 1 |
| `face_50_x` | px |
| `face_50_y` | px |
| `face_50_score` | 1 |
| `face_51_x` | px |
| `face_51_y` | px |
| `face_51_score` | 1 |
| `face_52_x` | px |
| `face_52_y` | px |
| `face_52_score` | 1 |
| `face_53_x` | px |
| `face_53_y` | px |
| `face_53_score` | 1 |
| `face_54_x` | px |
| `face_54_y` | px |
| `face_54_score` | 1 |
| `face_55_x` | px |
| `face_55_y` | px |
| `face_55_score` | 1 |
| `face_56_x` | px |
| `face_56_y` | px |
| `face_56_score` | 1 |
| `face_57_x` | px |
| `face_57_y` | px |
| `face_57_score` | 1 |
| `face_58_x` | px |
| `face_58_y` | px |
| `face_58_score` | 1 |
| `face_59_x` | px |
| `face_59_y` | px |
| `face_59_score` | 1 |
| `face_60_x` | px |
| `face_60_y` | px |
| `face_60_score` | 1 |
| `face_61_x` | px |
| `face_61_y` | px |
| `face_61_score` | 1 |
| `face_62_x` | px |
| `face_62_y` | px |
| `face_62_score` | 1 |
| `face_63_x` | px |
| `face_63_y` | px |
| `face_63_score` | 1 |
| `face_64_x` | px |
| `face_64_y` | px |
| `face_64_score` | 1 |
| `face_65_x` | px |
| `face_65_y` | px |
| `face_65_score` | 1 |
| `face_66_x` | px |
| `face_66_y` | px |
| `face_66_score` | 1 |
| `face_67_x` | px |
| `face_67_y` | px |
| `face_67_score` | 1 |
| `left_hand_root_x` | px |
| `left_hand_root_y` | px |
| `left_hand_root_score` | 1 |
| `left_thumb_1_x` | px |
| `left_thumb_1_y` | px |
| `left_thumb_1_score` | 1 |
| `left_thumb_2_x` | px |
| `left_thumb_2_y` | px |
| `left_thumb_2_score` | 1 |
| `left_thumb_3_x` | px |
| `left_thumb_3_y` | px |
| `left_thumb_3_score` | 1 |
| `left_thumb_4_x` | px |
| `left_thumb_4_y` | px |
| `left_thumb_4_score` | 1 |
| `left_forefinger_1_x` | px |
| `left_forefinger_1_y` | px |
| `left_forefinger_1_score` | 1 |
| `left_forefinger_2_x` | px |
| `left_forefinger_2_y` | px |
| `left_forefinger_2_score` | 1 |
| `left_forefinger_3_x` | px |
| `left_forefinger_3_y` | px |
| `left_forefinger_3_score` | 1 |
| `left_forefinger_4_x` | px |
| `left_forefinger_4_y` | px |
| `left_forefinger_4_score` | 1 |
| `left_middle_finger_1_x` | px |
| `left_middle_finger_1_y` | px |
| `left_middle_finger_1_score` | 1 |
| `left_middle_finger_2_x` | px |
| `left_middle_finger_2_y` | px |
| `left_middle_finger_2_score` | 1 |
| `left_middle_finger_3_x` | px |
| `left_middle_finger_3_y` | px |
| `left_middle_finger_3_score` | 1 |
| `left_middle_finger_4_x` | px |
| `left_middle_finger_4_y` | px |
| `left_middle_finger_4_score` | 1 |
| `left_ring_finger_1_x` | px |
| `left_ring_finger_1_y` | px |
| `left_ring_finger_1_score` | 1 |
| `left_ring_finger_2_x` | px |
| `left_ring_finger_2_y` | px |
| `left_ring_finger_2_score` | 1 |
| `left_ring_finger_3_x` | px |
| `left_ring_finger_3_y` | px |
| `left_ring_finger_3_score` | 1 |
| `left_ring_finger_4_x` | px |
| `left_ring_finger_4_y` | px |
| `left_ring_finger_4_score` | 1 |
| `left_pinky_finger_1_x` | px |
| `left_pinky_finger_1_y` | px |
| `left_pinky_finger_1_score` | 1 |
| `left_pinky_finger_2_x` | px |
| `left_pinky_finger_2_y` | px |
| `left_pinky_finger_2_score` | 1 |
| `left_pinky_finger_3_x` | px |
| `left_pinky_finger_3_y` | px |
| `left_pinky_finger_3_score` | 1 |
| `left_pinky_finger_4_x` | px |
| `left_pinky_finger_4_y` | px |
| `left_pinky_finger_4_score` | 1 |
| `right_hand_root_x` | px |
| `right_hand_root_y` | px |
| `right_hand_root_score` | 1 |
| `right_thumb_1_x` | px |
| `right_thumb_1_y` | px |
| `right_thumb_1_score` | 1 |
| `right_thumb_2_x` | px |
| `right_thumb_2_y` | px |
| `right_thumb_2_score` | 1 |
| `right_thumb_3_x` | px |
| `right_thumb_3_y` | px |
| `right_thumb_3_score` | 1 |
| `right_thumb_4_x` | px |
| `right_thumb_4_y` | px |
| `right_thumb_4_score` | 1 |
| `right_forefinger_1_x` | px |
| `right_forefinger_1_y` | px |
| `right_forefinger_1_score` | 1 |
| `right_forefinger_2_x` | px |
| `right_forefinger_2_y` | px |
| `right_forefinger_2_score` | 1 |
| `right_forefinger_3_x` | px |
| `right_forefinger_3_y` | px |
| `right_forefinger_3_score` | 1 |
| `right_forefinger_4_x` | px |
| `right_forefinger_4_y` | px |
| `right_forefinger_4_score` | 1 |
| `right_middle_finger_1_x` | px |
| `right_middle_finger_1_y` | px |
| `right_middle_finger_1_score` | 1 |
| `right_middle_finger_2_x` | px |
| `right_middle_finger_2_y` | px |
| `right_middle_finger_2_score` | 1 |
| `right_middle_finger_3_x` | px |
| `right_middle_finger_3_y` | px |
| `right_middle_finger_3_score` | 1 |
| `right_middle_finger_4_x` | px |
| `right_middle_finger_4_y` | px |
| `right_middle_finger_4_score` | 1 |
| `right_ring_finger_1_x` | px |
| `right_ring_finger_1_y` | px |
| `right_ring_finger_1_score` | 1 |
| `right_ring_finger_2_x` | px |
| `right_ring_finger_2_y` | px |
| `right_ring_finger_2_score` | 1 |
| `right_ring_finger_3_x` | px |
| `right_ring_finger_3_y` | px |
| `right_ring_finger_3_score` | 1 |
| `right_ring_finger_4_x` | px |
| `right_ring_finger_4_y` | px |
| `right_ring_finger_4_score` | 1 |
| `right_pinky_finger_1_x` | px |
| `right_pinky_finger_1_y` | px |
| `right_pinky_finger_1_score` | 1 |
| `right_pinky_finger_2_x` | px |
| `right_pinky_finger_2_y` | px |
| `right_pinky_finger_2_score` | 1 |
| `right_pinky_finger_3_x` | px |
| `right_pinky_finger_3_y` | px |
| `right_pinky_finger_3_score` | 1 |
| `right_pinky_finger_4_x` | px |
| `right_pinky_finger_4_y` | px |
| `right_pinky_finger_4_score` | 1 |

</details>

## Example

```python
from senselab_core.kernel.results import Intervals
from senselab_core.runtime.video_io import open_video

import senselab as sl

# Boxes of one person, marked by hand or found by a tool: a row for each, 0.5 s long.
video = open_video("home.mp4")
half = 500_000_000
boxes = Intervals(
    start_ns=[0, half],
    end_ns=[half, 2 * half],
    label=["adult", "adult"],
    clock_id=video.anchor.clock_id,
    time_step_ns=1,
    value_names=("x", "y", "width", "height"),
    value_units=("px",) * 4,
    values=[[40.0, 20.0, 180.0, 400.0], [60.0, 20.0, 180.0, 400.0]],
)
poses = sl.video.body_pose(video, boxes).outputs["poses"]
height = poses.values[:, poses.value_names.index("left_wrist_y")]  # in pixels from the top of the frame

# The feet as well, and a guess of the depth in meters:
mediapipe = "litert-community/MediaPipe-PoseLandmarker-Heavy@8a9deee6a176119dbaf22006b4a1db71fd889d82"
deep = sl.video.body_pose(video, boxes, model=mediapipe).outputs["poses"]

# Body, feet, face, and hands, for research and non-commercial use:
config = sl.RunConfig(licenses=sl.LicensePolicy(accept={"Tau-J/RTMPose"}))
with sl.use(config=config):
    whole = sl.video.body_pose(video, boxes, model="Tau-J/RTMPose@cd4d7095f5cfc9cfc4f46289bee91ea4a1e1d9fd").outputs["poses"]
```

## Limits and accuracy

- `movenet` and `mediapipe` need the head up in the picture. Where the body lies across it or is upside down, or the video is turned without saying so, their points are wrong. For 500 upright people of COCO the likeness to the labels, OKS, fell from 0.81 to 0.46, 0.28, and 0.45 with `movenet` when the picture was turned by 90, 180, and 270 degrees, and from 0.70 to 0.16, 0.11, and 0.19 with `mediapipe`. The middle score of `movenet` fell too, from 0.53 to 0.26, 0.13, and 0.25; that of `mediapipe` stayed at 0.96 or more. Lying is no trouble in itself: drawn infants on their backs with the head up gave 0.94 with both. Use `rtmw` for the others: it fell least, from 0.92 to 0.90, 0.77, and 0.90.
- The default, `movenet`, is the one most people can use: its license is not refused, it needs no sign-up, and it runs on an ordinary computer. It is not the most accurate: `rtmw` came much closer to the labels.
- Google's model card of `movenet` names pictures from YouTube among those it was trained on, and states no terms for them.
- Every box gets a pose, also a box with nobody in it. Boxes that a finder got wrong give wrong poses.
- Several people: where they overlap, a point can be on the other person. The model card of `movenet` says that it is not for pictures of several people. With the boxes of labeled public pictures (COCO val2017), the pose was more like another labeled person's for 16 % of the people whose boxes overlap by more than a fifth with `movenet`, for 14 % with `mediapipe`, and for 4.5 % with `rtmw`.
- Hidden limbs get a place too, and it is a guess. The points that people had marked as hidden were off by 10 % of the box in the middle case with `movenet`, against 2 % for those in view; with `mediapipe` by 18 % against 3 %, and with `rtmw` by 4 % against 1.3 %. The scores tell them apart only in part: `movenet` gave the hidden ones 0.24 and the others 0.52, `mediapipe` 0.98 and 1.00.
- Small people are measured less well. On COCO's scale from 0 to 1, `movenet` reached 0.69 for everybody and 0.59 for people under 100 pixels high, `mediapipe` 0.52 and 0.38, and `rtmw` 0.87 and 0.83.
- Hardly tested on young children: 12 babies and toddlers and 79 older children of COCO were measured about as well as adults of like size. Not tested on people with a movement disorder, in a wheelchair, or with a prosthesis.
- The scores of no backend are fitted to how often a point is right, and each has a scale of its own.
- The meters of `mediapipe` are the model's guess from one picture, not a measurement, and were not tested.
- Each frame is measured on its own, so points shake from frame to frame. Smooth the series before you take a speed from them.

<a id="choosing-a-backend"></a>

## Choosing a model

**The default model.** A default model is chosen because most people can use it, not for best performance. Why this one: Its license is Apache-2.0, it needs no sign-up (the file is fetched from Kaggle), and it runs on a CPU. More accurate where it was measured: `Tau-J/RTMPose`, which came closer to the labels of 500 upright people of COCO (OKS 0.919 against 0.811), and is refused until you accept its terms ([source](https://github.com/sensein/senselab/discussions/1327)). [How to choose another](../concepts.html#default-models).

Name a model as `model=sl.video.body_pose.models.<name>`, or give its id and commit as the last column of the table below writes it; `print(sl.video.body_pose.models)` shows the table in short. The model picks the backend: among backends that serve the model, the first listed runs, unless the execution profile's `stack_preferences` name another ([Concepts](../concepts.html#choosing-a-backend)).

| Backend | Pick it when | Runs in | Devices | GPU memory | Code: commercial use | Models: commercial use |
|---|---|---|---|---|---|---|
| `mediapipe` (stack `body-pose`) | 33 points of the body, by the network of Google's Pose Landmarker. Choose it for the heels, the tips of the feet, and a guess of the depth. Its scores stay high where it is wrong. | own env `body-pose` | cpu | - | yes | yes |
| `movenet` (stack `body-pose`) | The default, and the fastest: 17 points of the body in 2D, without feet, hands, or face, by Google's MoveNet Thunder, Google's own file with 16-bit weights, fetched from Kaggle without sign-up. | own env `body-pose` | cpu | - | yes | yes |
| `rtmw` (stack `body-pose`) | 133 points of body, feet, face, and hands, and the closest to the labels. Choose it for hands, face, or toes, and for people who overlap or are not upright. It is about ten times slower than `movenet`. Refused until you allow it: labels it was trained on are for research and non-commercial use only. | own env `body-pose` | cpu | - | yes | yes |

Models:

| Name | Default | License | Commercial use | Runs by default | Sign-up | GPU | What it gives | Longest input | Backends | Model |
|---|---|---|---|---|---|---|---|---|---|---|
| `MoveNet` | yes | Apache-2.0 | yes | yes | no | not used | 17 points of the body in 2D, without feet, hands, or face; the fastest | - | movenet | `url:https://www.kaggle.com/api/v1/models/google/movenet/TfLite/singlepose-thunder-tflite-float16/1/download/4.tflite#sha256=41641538679ec79b07d4101e591dda47d098c09af29607674b2a40b8a3798dd3` |
| `MediaPipePose` |  | Apache-2.0 | yes | yes | no | not used | 33 points of the body, with heels, tips of the feet, and a guess of the depth | - | mediapipe | `litert-community/MediaPipe-PoseLandmarker-Heavy@8a9deee6a176119dbaf22006b4a1db71fd889d82` |
| `RTMW` |  | Apache-2.0; the file is named for its training data, Cocktail14, which holds COCO-WholeBody, whose terms allow research and non-commercial use only (https://github.com/jin-s13/COCO-WholeBody) | yes | refused until you allow it | no | not used | 133 points of body, feet, face, and hands; about ten times slower than MoveNet | - | rtmw | `Tau-J/RTMPose@cd4d7095f5cfc9cfc4f46289bee91ea4a1e1d9fd` |

Refused until you allow it, for its license: `Tau-J/RTMPose`. [Licenses](../concepts.html#licenses) says why and how.

<a id="api-details"></a>

## Settings and programming details

Measure where the joints of the person in each box are: named points in pixels, each with a score.

`boxes` says who and when: a row per person and frame, with the four columns of a box in pixels of the upright
frame, from any tool that finds people, or from `video.track`. The task finds nobody itself. `poses` has the same
rows in the same order with all their columns, so also `track`, and those of the pose added. With a track, the
rows of one person are series over time: `signal.select_rows` with `column="track"` keeps them.

Each point has its place (`left_wrist_x`, `left_wrist_y`) and the model's score (`left_wrist_score`). Which points
there are depends on the backend, and one that a backend does not have is no column. Points of the same name are
the same place in all. Without a `model`, `movenet` measures 17 points of the body, in 2D: no feet, hands, or face.
`mediapipe` gives 33 points of the body, also in meters from the middle of the hips (`left_wrist_world_x` to the
image's right, `_world_y` down, `_world_z` away from the camera), whether the point is in the picture at all
(`left_wrist_presence`), and how sure it is that a person is there (`pose_score`). `rtmw` gives 133: 17 of the
body, the feet, 68 of the face (`face_0` to `face_67`), and 21 of each hand.

The scores of each backend are on a scale of its own, so a threshold for one is wrong for another. For upright
people the middle one is 0.5 with `movenet`, 1.0 with `mediapipe`, and 4 with `rtmw`, which can pass 10.

| Points, each after `left_` and `right_` unless noted | `movenet` | `mediapipe` | `rtmw` |
| --- | --- | --- | --- |
| `nose` (no side), `eye`, `ear`, `shoulder`, `elbow`, `wrist` | yes | yes | yes |
| `hip`, `knee`, `ankle` | yes | yes | yes |
| `heel` | no | yes | yes |
| `eye_inner`, `eye_outer`, `thumb`, `index`, `pinky`, `foot_index` | no | yes | no |
| `mouth_left`, `mouth_right` (whole names) | no | yes | no |
| `big_toe`, `small_toe`, `hand_root`, and four of each finger, `thumb_4` the tip | no | no | yes |
| `face_0` to `face_67` (no side) | no | no | yes |

How close each came to points that people had marked, for the points of the body, on COCO's scale (OKS) from 0
to 1. `movenet` and `rtmw` were trained on COCO, which favors them there. The rows of cyclists and art are the
fairer ones for `movenet`; `rtmw` was trained on other art too.

| People, in the boxes of the labels | `movenet` | `mediapipe` | `rtmw` |
| --- | --- | --- | --- |
| Everyday pictures, COCO val2017 (6,352) | 0.69 | 0.52 | 0.87 |
| Those whose box shares over a fifth with another's (1,137) | 0.57 | 0.38 | 0.83 |
| Those under 100 pixels high (1,641) | 0.59 | 0.38 | 0.83 |
| Cyclists (480) | 0.91 | 0.80 | 0.97 |
| People in works of art (3,821) | 0.63 | 0.59 | 0.89 |
| Drawn infants on their backs, head up in the picture (600) | 0.94 | 0.94 | 0.96 |
| 500 upright people of COCO | 0.81 | 0.70 | 0.92 |
| The same, turned by 90, 180, and 270 degrees | 0.46, 0.28, 0.45 | 0.16, 0.11, 0.19 | 0.90, 0.77, 0.90 |

A row is measured once, in the first frame that starts in it. The result's record, under `senselab:validation`,
counts the rows of several frames (`rows_of_several_frames`), the frames in them that were not measured
(`frames_not_measured`), the rows in which no frame starts (`rows_without_a_frame`), and the boxes in a video whose
pixels are not square (`boxes_in_pixels_not_square`), in which the model sees people squeezed or stretched. For a
pose in every frame, give a row for every frame: set the finder's `fps`. A row without a box, or without a frame,
has no pose (NaN).

Every box gets a pose, whoever is in it, and also when nobody is. Nothing is chosen, left out, or smoothed over
time. "Left" and "right" are the person's.

A rotation that the file states is applied, and the boxes are read in upright pixels. A box may pass the edge of
the frame, but not lie outside it.

`senselab.video.body_pose(...)` runs the task once. `senselab.video.BodyPose(...)` configures it without running it: call it, `.map` it over a dataset or add it to a `Pipeline`. The same call as JSON, for an agent or a script: `{"task": "video.body_pose", "inputs": {"video": "<path>", "boxes": "<object>"}, "params": {}, "model": "url:https://www.kaggle.com/api/v1/models/google/movenet/TfLite/singlepose-thunder-tflite-float16/1/download/4.tflite#sha256=41641538679ec79b07d4101e591dda47d098c09af29607674b2a40b8a3798dd3", "backend_params": {}}`.

### Inputs

| Port | Type | Given as |
|---|---|---|
| `video` | `Video` | The video that shows the people. Give a path to a local file, read when the call runs, or the Video object. |
| `boxes` | `Intervals` | Who to measure and when: a row for each person in each frame, with columns for the `x`, `y`, `width`, and `height` of a box around the whole body, in pixels. They come from a tool that finds people, from `video.track` over its rows, or from your own marks. The task finds nobody itself. Give the Intervals object as its format schema gives it; a string is not read as a path. |

### Settings

Params of a task that reads the box of each row it is given.

| Param | Type | Default | Meaning |
|---|---|---|---|
| `box` | string or null | `null` | What the names of the box's columns start with: `face_` for `face_x`, `face_y`, `face_width`, and `face_height`, an empty text for `x`, `y`, `width`, and `height`. None: the only box the rows have. |

Constraints between inputs or settings:

- `{"kind": "inputs_agree", "ports": ["video", "boxes"], "property": "clock_id"}`

### Settings of one backend

Params of the `mediapipe` backend, given as `backend_params={"mediapipe": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `settings` | object | `{"box_scale": 1.25, "looks": 2}` |  |

Params of the `movenet` backend, given as `backend_params={"movenet": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `settings` | object | `{"box_scale": 1.0}` |  |

Params of the `rtmw` backend, given as `backend_params={"rtmw": {...}}`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `settings` | object | `{"box_scale": 1.25}` |  |

### Versions and licenses of the code

| Backend | Version | Code license | Copyleft | Supports |
|---|---|---|---|---|
| `mediapipe` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-2-Clause-Patent) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (BSD-3-Clause-Clear) AND (FTL OR GPL-2.0-or-later) AND (GPL-2.0-only) AND (GPL-2.0-or-later) AND (GPL-3.0-or-later WITH GCC-exception-3.1) AND (LGPL-2.1-or-later) AND (LGPL-3.0-or-later) AND (LGPL-3.0-or-later OR GPL-2.0-or-later) AND (MIT) AND (MPL-2.0 AND MIT) AND (PSF-2.0) AND (Zlib) AND (libpng-2.0) | strong | every value |
| `movenet` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-2-Clause-Patent) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (BSD-3-Clause-Clear) AND (FTL OR GPL-2.0-or-later) AND (GPL-2.0-only) AND (GPL-2.0-or-later) AND (GPL-3.0-or-later WITH GCC-exception-3.1) AND (LGPL-2.1-or-later) AND (LGPL-3.0-or-later) AND (LGPL-3.0-or-later OR GPL-2.0-or-later) AND (MIT) AND (MPL-2.0 AND MIT) AND (PSF-2.0) AND (Zlib) AND (libpng-2.0) | strong | every value |
| `rtmw` | 1 | (Apache-2.0) AND (Apache-2.0 OR BSD-2-Clause) AND (BSD-2-Clause) AND (BSD-2-Clause-Patent) AND (BSD-3-Clause) AND (BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0) AND (BSD-3-Clause-Clear) AND (FTL OR GPL-2.0-or-later) AND (GPL-2.0-only) AND (GPL-2.0-or-later) AND (GPL-3.0-or-later WITH GCC-exception-3.1) AND (LGPL-2.1-or-later) AND (LGPL-3.0-or-later) AND (LGPL-3.0-or-later OR GPL-2.0-or-later) AND (MIT) AND (MPL-2.0 AND MIT) AND (PSF-2.0) AND (Zlib) AND (libpng-2.0) | strong | every value |

### Machine-readable

[video.body_pose.json](video.body_pose.json) is the full JSON Schema; the [task catalogue](../tasks.json) holds this page's entry. Version 1.

### What the record of a result counts

- The result's record, under `senselab:validation`, counts: `rows_of_several_frames`, rows that hold several frames, of which the first was measured; `frames_not_measured`, frames in those rows after the first; `rows_without_a_frame`, rows in which no frame starts, so they have no pose; `boxes_in_pixels_not_square`, boxes in a video whose pixels are not square, so people look squeezed or wide.
