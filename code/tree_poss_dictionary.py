import math
from dataclasses import dataclass
from collections import defaultdict
import random


@dataclass
class YogaLandmarkClass:
    x: float
    y: float
    z: float



class YogaDetectFunctionClass:
    def __init__(
        self,
        left_wrist=None, left_shoulder=None, right_wrist=None, right_shoulder=None,
        left_ankle=None, right_knee=None, right_ankle=None, left_knee=None, left_hip=None,right_hip=None):


        self.landmarks = {
            "left_wrist": left_wrist,
            "left_shoulder": left_shoulder,
            "right_wrist": right_wrist,
            "right_shoulder": right_shoulder,
            "left_ankle": left_ankle,
            "right_knee": right_knee,
            "right_ankle": right_ankle,
            "left_knee": left_knee, 
            "left_hip": left_hip,
            "right_hip": right_hip

        }

        self.pose_methods = {
            "tree": self.calculate_tree_pose
        }

    def __repr__(self):
        descript = 'left_angular 的函數就是統一處理有關於左邊角度的函數，right_angular 以此類推，因為左邊角度跟右邊角度的做法不太依樣，所以先切出來'
        return descript

    @staticmethod
    def random_landmark(low=0, high=1):

        return YogaLandmarkClass(
            float(format(random.uniform(low, high), ".3f")),
            float(format(random.uniform(low, high), ".3f")),
            float(format(random.uniform(low, high), ".3f"))
        )

    def landmark_to_dict(self, landmark):
        return {"x": landmark.x, "y": landmark.y, "z": landmark.z}
    
    def serialize_new_params_list(self, new_params_list):

        serializable_list = []
        for params in new_params_list:
            serializable_params = {k: self.landmark_to_dict(v) for k, v in params.items()}
            serializable_list.append(serializable_params)

        return serializable_list



    def update_landmarks(self, updates: dict):
        for key, value in updates.items():
            if key not in self.landmarks:
                raise KeyError(f"Invalid landmark key: {key}")
            if not isinstance(value, YogaLandmarkClass):
                raise TypeError(f"Expected YogaLandmark for {key}, got {type(value)}")
            self.landmarks[key] = value


    def get_landmarks_value(self):
        return dict(self.landmarks)

    def get_pose_names(self):
        return list(self.pose_methods.keys())
    
    def angle_between_two_points(self, p1, p2):
        """
        計算兩點之間的角度（相對於水平線，單位：度）
        p1, p2: 兩個點，具有 .x 和 .y 屬性
        特別注意，因為這邊是反轉坐標系(螢幕坐標系)，所以從 p2.y - p1.y 變成 p1.y - p2.y
        """
        dx = p2.x - p1.x
        dy = p1.y - p2.y
        angle_rad = math.atan2(dy, dx)  # atan2 會考慮象限
        angle_deg = math.degrees(angle_rad)
        return angle_deg

    
    def calc_angle(self, a, b, c):
        ab = (a.x - b.x, a.y - b.y)
        cb = (c.x - b.x, c.y - b.y)
        dot = ab[0] * cb[0] + ab[1] * cb[1]
        mag_ab = math.sqrt(ab[0] ** 2 + ab[1] ** 2)
        mag_cb = math.sqrt(cb[0] ** 2 + cb[1] ** 2)
        if mag_ab * mag_cb == 0:
            return 0
        return math.degrees(math.acos(dot / (mag_ab * mag_cb)))
    
    def distance(self, p1, p2):
        return math.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2)


    # === Tree Pose 偵測函式 ===
    def calculate_tree_pose(self):


        tree_pose_angle_value = {}
        tree_pose_distance_value = {}
        tree_pose_angle_value['pose_type'] = 'tree_pose'
        tree_pose_distance_value['pose_type'] = 'tree_pose'

        left_wrist, right_wrist, left_shoulder, right_shoulder, \
        left_ankle, right_ankle, left_knee, right_knee = (
            self.landmarks[k] for k in [
                "left_wrist", "right_wrist", "left_shoulder", "right_shoulder",
                "left_ankle", "right_ankle", "left_knee", "right_knee"
            ]
        )

        # Angle
        left_elbow_angle = self.angle_between_two_points(left_shoulder, left_wrist)
        right_elbow_angle = self.angle_between_two_points(right_shoulder, right_wrist)
        tree_pose_angle_value['left_elbow_angle'] = left_elbow_angle
        tree_pose_angle_value['right_elbow_angle'] = right_elbow_angle

        # Distance
        left_leg_distance = self.distance(left_ankle, left_knee)
        right_leg_distance = self.distance(right_ankle, right_knee)
        tree_pose_distance_value['left_leg_distance'] = left_leg_distance
        tree_pose_distance_value['right_leg_distance'] = right_leg_distance


        return tree_pose_angle_value, tree_pose_distance_value


    def tree_pose_threshold(self):

        left_wrist, right_wrist, left_shoulder, right_shoulder, \
        left_ankle, right_ankle, left_knee, right_knee = (
            self.landmarks[k] for k in [
                "left_wrist", "right_wrist", "left_shoulder", "right_shoulder",
                "left_ankle", "right_ankle", "left_knee", "right_knee"
            ]
        )

        hands_up = (left_wrist.y < left_shoulder.y + 0.1) and (right_wrist.y < right_shoulder.y + 0.1)
        left_leg_up = left_ankle.y < right_knee.y + 0.1
        right_leg_up = right_ankle.y < left_knee.y + 0.1
        one_leg_up = (left_leg_up and not right_leg_up) or (right_leg_up and not left_leg_up)

        return hands_up and one_leg_up

class InteravalFunctionClass:
    
    def __init__(self):
        pass

    def __repr__(self):
        describe = '現在只有做 Left 那一邊，要注意'
        return describe
        
    def computing_interval(self, pose_type, pose_describe, upper_bound, lower_bound, num_of_interval):

        
        if type(num_of_interval) != int:
            raise TypeError('the type of num_of_interval should be integral')
        
        if num_of_interval <= 1:
            raise Exception('num_of_interval should at less bigger than one')

        if upper_bound < lower_bound:
            raise Exception('upper_bound should bigger than lower_bound')

    
        
        # 左手 (鏡像)
        if pose_type == 'left_angle':
            if pose_describe == 'tree_pose_left_hands_up':
                if lower_bound != -90:
                    raise Exception('lower_bound should equal to -90 in tree pose left hand on')
                if upper_bound > 0:
                    raise Exception('upper_bound should less than 0 in tree pose left hand on')


        _temp_start_value = lower_bound
        _interval = [_temp_start_value]
        critical_range = (upper_bound - lower_bound) / num_of_interval

        for _ in range(num_of_interval):
            _interval.append(_temp_start_value + critical_range)
            _temp_start_value = _interval[-1]

        if len(_interval) != (num_of_interval+1):
            raise Exception('The length of interval should equal to num_of_interval + 1')

        return _interval




    def computing_single_location_value(self, 
                                        pose_type,
                                        pose_describe,
                                        _interval, 
                                        test_angle):

        '''
        這一個函數是拿來測試用，就是在單一的指定 angle 所得到的方式
        在 tree pose 的


        '''


        information_dictionary = defaultdict(dict)
        location_boolen_value = None
        interval_array = []
        test_angle_location = []
        loss_value = []

        for i in range(len(_interval) - 1):
            interval_array.append([_interval[i], _interval[i+1]])

        for i in range(len(interval_array)):
            
            if interval_array[i][0] <= test_angle <= interval_array[i][1]:
                test_angle_location.append(True)
            else:
                test_angle_location.append(False)


        # 這邊的 location_boolen_value 如果是 Ture 就代表在
        location_boolen_value = any(test_angle_location)
        
        

        if location_boolen_value == True:
            true_index = next((i for i, v in enumerate(test_angle_location) if v), None)
            loss_value = [None] * len(interval_array)
            loss_value[true_index] = abs(test_angle - interval_array[true_index][0])


        information_dictionary['boolen']['location_boolen_value'] = location_boolen_value
        information_dictionary['array']['_interval'] = _interval
        information_dictionary['array']['interval_array'] = interval_array
        information_dictionary['array']['test_angle_location'] = test_angle_location
        information_dictionary['array']['loss_value'] = loss_value
        information_dictionary['text']['pose_type'] = pose_type
        information_dictionary['text']['pose_describe'] = pose_describe
        

        return information_dictionary

        




