import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import math
import random
import torch
from torch import nn
from bc_model import BCPolicy

class ParkingEnv(gym.Env):


    def __init__(self):
        self.dt = 0.1
        self.length = 4.0
        self.width = 2.0
        self.wheelbase = 2.5

        self.max_steering = np.deg2rad(30)
        self.max_speed = 1.0
        self.max_acceleration = 2.0
        self.max_steps = 400

        self.x = 14 + 2*(random.random()-0.5)
        self.y = 10 + 2*(random.random()-0.5)
        self.theta = (math.pi/2+ 0.2*(random.random()-0.5)) * (1 if random.random()>0.5 else -1)
        self.v = 0
        self.steering = 0

        self.goal_x = 8
        self.goal_y = 10
        self.goal_theta = 0
        self.obstacles = [(3.5,6,2,8)]
        if random.random()>0.4:
            self.obstacles.append((6, 6.5, 4, 2))
        if random.random()>0.4:
            self.obstacles.append((6, 11.5, 4, 2))
        # (3.5,6,2,8), (6, 6.5, 4, 2), (6, 11.5, 4, 2)

        self.ray_angles = [ 0, math.pi/4, -math.pi/4, math.pi/2, -math.pi/2, math.pi, 3*math.pi/4, -3*math.pi/4]
        self.edge_distance = []
        for angle in self.ray_angles:
            d = self.compute_edge_distance(angle)
            self.edge_distance.append(d)

        metadata = {"render_modes": ["human"]}

        self.observation_space = spaces.Box(
        low=-1.0, high=1.0,
        shape=(15,),
        dtype=np.float64)

        self.action_space = spaces.Box(
        low=np.array([-1.0, -1.0]),
        high=np.array([1.0, 1.0]),
        dtype=np.float64)

        self.prev_distance = None
        self.prev_heading_error = None
        self.best_error = None
        self.prev_steer = None
        self.prev_v = None
        self.v_history=[0]*10
        self.steer_history=[0]*10
        self.static_count=0
        self.steps = 0

        self.screen_width = 800
        self.screen_height = 800
        self.world_size = 20
        self.w_to_s = int(self.screen_width / self.world_size)
        self.screen = None
        self.clock = None

        self.model=BCPolicy(15, 2)
        self.model.load_state_dict(torch.load("bc_policy_reverse_park.pth"))
        self.model.eval()
        self.obs=None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.x = 14 + 2*(random.random()-0.5)
        self.y = 10 + 20*(random.random()-0.5)
        """
        while (self.x-8)**2+(self.y-10)**2<=0.3**2:
            self.x = 8 + (random.random()-0.5)
            self.y = 10 + (random.random()-0.5)        
        """
        
        while abs(self.y-self.goal_y)<1:
            self.y = 10 + 20*(random.random()-0.5)
        
        
        #self.theta = (random.random()-0.5) # +math.pi/2*(1 if random.random() >0.5 else 3)
        self.theta = math.pi/2*(1 if random.random()>0.5 else 3) + (random.random()-0.5)*0.25
        self.v = 0.0 
        self.steering = 0.0

        self.obstacles = [(3.5,6,2,8)]
        
        if random.random()>0.4:
            self.obstacles.append((6, 6.5, 4, 2))
        if random.random()>0.4:
            self.obstacles.append((6, 11.5, 4, 2))
        
        

        self.prev_distance = None
        self.prev_heading_error = None
        self.best_error = None
        self.prev_steer = None
        self.prev_v = None
        self.v_history=[0]*10
        self.steer_history=[0]*10
        self.static_count=0
        self.steps = 0

        obs = self._get_obs()
        self.obs=obs

        return obs, {}

    def step(self, action):
        obs_tensor = torch.tensor(self.obs,dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            model_action = self.model(obs_tensor)
        model_action = model_action.squeeze(0).numpy()
        steer_action = action[0]*0.2 + model_action[0]
        accel_action = action[1]*0.2 + model_action[1]

        delta = steer_action * self.max_steering
        acceleration = accel_action * self.max_acceleration
        if acceleration!=0 and abs(acceleration) < 0.01:   
            acceleration = (0.01 if acceleration>0 else -0.01)
        """
        self.v += acceleration * self.dt
        self.v = np.clip(self.v,-self.max_speed, self.max_speed)
        self.v = round(self.v, 3)
        """
        if(abs(accel_action) > 0.1):
            self.v = 1 if accel_action > 0.25 else -1
        else:
            self.v = 0
        if self.v==0:
            self.static_count+=1
        else:
            self.static_count=0
        if self.static_count>10:
            if abs(accel_action) > 0:
                self.v = 1 if accel_action > 0 else -1
    
        self.x += self.v * np.cos(self.theta) * self.dt
        self.y += self.v * np.sin(self.theta) * self.dt
        self.theta += ( self.v / self.wheelbase * np.tan(delta) * self.dt)
        if abs(self.theta) > math.pi:
            self.theta = -2*math.pi+self.theta if self.theta > 0 else 2*math.pi+self.theta
        
        car_poly = self.get_corners()
        collision = False
        
        for obs in self.obstacles:
            obs_poly = obstacle_corners(obs)
            if check_collision(car_poly, obs_poly):
                collision = True
                break

        distance = np.sqrt((self.x - self.goal_x)**2 + (self.y - self.goal_y)**2)
        heading_error = abs( self.theta - self.goal_theta )

        # 初始化上一狀態
        if self.prev_distance is None:
            self.prev_distance = distance
            self.prev_heading_error = heading_error
            self.prev_steer = steer_action
            self.prev_v = self.v

        if self.best_error is None or (self.best_error>(2.0*distance+10.0*heading_error)*0.005):
            self.best_error=(2.0*distance+10.0*heading_error)*0.005

        # 只獎勵「進步」，不直接罰絕對值
        progress_reward = 2.0 * (self.prev_distance - distance) \
                        + 10.0 * (self.prev_heading_error - heading_error)
 
        # 小的時間成本，鼓勵更快完成，但不要太大
        time_penalty = -(float)(10/self.max_steps)
        # 動作平滑一點，避免亂抖
        control_penalty = -0.05*abs(steer_action)*abs(self.v) -0.05*abs(self.v)\
                          -abs(self.prev_steer-steer_action) - abs(self.prev_v - self.v)
        reward = time_penalty + control_penalty - self.best_error +progress_reward 

        success = ( distance < 0.3 and heading_error < 0.04 and abs(self.v)<0.001)

        if collision:
            reward = -150.0
            terminated = True
        elif success:
            reward = 300.0 + 20.0 * (1.0 - self.steps / self.max_steps)
            terminated = True
        else:
            terminated = False

        truncated = (self.steps >= self.max_steps) or distance > 20
        self.steps+=1

        if truncated:
            reward = 300.0 - self.best_error*2000
            #-20*max(0, distance-0.3) - 100*max(0, heading_error-0.04) - max(0, self.max_steps-self.steps)*0.01

        self.prev_distance = distance
        self.prev_heading_error = heading_error
        self.prev_steer = steer_action
        self.prev_v = self.v
    
        """
        distance = np.sqrt((self.x - self.goal_x)**2 + (self.y - self.goal_y)**2)
        heading_error = abs( self.theta - self.goal_theta )
        reward = ( -0.1*distance - 0.05*heading_error - 0.01)
        success = ( distance < 0.25 and heading_error < 0.03 and
                    abs(self.v) < 0.001 and abs(accel_action) < 0.001)
        if collision:
            reward -= 100
        if success:
            reward += 100
        self.steps+=1
        terminated = collision or success
        truncated = self.steps >= 50000
        """
        obs = self._get_obs()
        info = {"distance": distance,
                "heading_error": heading_error,
                "v": self.v,
                "is_success": success}
        self.obs=obs
        return obs, reward, terminated, truncated, info

    def _get_obs(self):
        dx = self.goal_x - self.x
        dy = self.goal_y - self.y
        x_r = ( np.cos(self.theta) * dx + np.sin(self.theta) * dy)
        y_r = ( -np.sin(self.theta) * dx + np.cos(self.theta) * dy)
        theta_err = self.theta - self.goal_theta
        for i in range(9,0,-1):
            self.v_history[i]=self.v_history[i-1]
            self.steer_history[i]=self.steer_history[i-1]
        self.v_history[0]= self.v/self.max_speed
        self.steer_history[0] = self.prev_steer if self.prev_steer is not None else 0
        distance_total=min(sum(self.v_history[i] for i in range(3)), 1) if sum(self.v_history[i] for i in range(3))>0\
                        else max(sum(self.v_history[i] for i in range(3)), -1)
        steer_total=sum(self.steer_history)*0.1
        ray_distances = []
        for i in range(len(self.ray_angles)):
            angle, distance = (self.ray_angles[i], self.edge_distance[i])
            d = self.cast_ray(angle, distance)
            ray_distances.append((d-distance)/self.max_ray_distance)

        steer=self.prev_steer if self.prev_steer is not None else 0
        
    
        obs = np.array([ x_r / 10, y_r / 10,
                    np.sin(theta_err), np.cos(theta_err),
                    self.v / self.max_speed,
                    0,
                    steer,
                    *ray_distances,
                ], dtype=np.float64)
        return obs

    def get_corners(self):
        corners = np.array([
            [ self.length/2,  self.width/2],
            [ self.length/2, -self.width/2],
            [-self.length/2, -self.width/2],
            [-self.length/2,  self.width/2],])
        
        R = np.array([
            [np.cos(self.theta), -np.sin(self.theta)],
            [np.sin(self.theta),  np.cos(self.theta)]
        ])
        world_corners = []
        for c in corners:
            rotated = R @ c
            world_corners.append([rotated[0] + self.x, rotated[1] + self.y])
        return np.array(world_corners)

    
    def _world_to_screen(self, x, y):
        px = int(x / self.world_size * self.screen_width)
        py = int(self.screen_height - y / self.world_size * self.screen_height)
        return px, py

    def render(self):
        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode(
                (self.screen_width,
                 self.screen_height)
            )
            self.clock = pygame.time.Clock()
        self.screen.fill((255,255,255))
        spot_length = 5
        spot_width = 2.5
        gx = self.goal_x
        gy = self.goal_y
        for y in [-2.5, 0, 2.5]:
            px, py = self._world_to_screen(gx, gy+y)
            pygame.draw.rect(
                self.screen,
                (0,255,0),
                (px- spot_length*self.w_to_s/2 , py- spot_width*self.w_to_s/2,
                 spot_length*self.w_to_s, spot_width*self.w_to_s),
                width=3)
        car_length = self.length
        car_width = self.width
        corners = np.array([
            [ car_length/2,  car_width/2],
            [ car_length/2, -car_width/2],
            [-car_length/2, -car_width/2],
            [-car_length/2,  car_width/2],
        ])
        R = np.array([
            [np.cos(self.theta), -np.sin(self.theta)],
            [np.sin(self.theta),  np.cos(self.theta)]
        ])
        world_corners = []

        for corner in corners:

            rotated = R @ corner

            wx = rotated[0] + self.x
            wy = rotated[1] + self.y

            world_corners.append(
                self._world_to_screen(wx, wy)
            )
        pygame.draw.polygon(
            self.screen,
            (0,0,255),
            world_corners
        )
        front_x = self.x + 2*np.cos(self.theta)
        front_y = self.y + 2*np.sin(self.theta)
        pygame.draw.line(
            self.screen,
            (255,0,0),
            self._world_to_screen(self.x, self.y),
            self._world_to_screen(front_x, front_y),
            width=3
        )

        for obs in self.obstacles:
            ox, oy, ow, oh = obs
            px, py = self._world_to_screen(ox, oy)
            pygame.draw.rect(
                self.screen,
                (100,100,100),
                (px, py-oh*self.w_to_s, ow*self.w_to_s, oh*self.w_to_s)
            )
        pygame.display.flip()
        self.clock.tick(60)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
        return
    
    def close(self):
        if self.screen is not None:
            pygame.quit()
        return

    def compute_edge_distance(self, relative_angle):
        if abs(math.cos(relative_angle))==1:
            return self.length/2
        elif abs(math.sin(relative_angle))==1:
            return self.width/2
        else:
            return min((self.length/2)/abs(math.cos(relative_angle)), (self.width/2)/abs(math.sin(relative_angle)))

    def cast_ray(self, relative_angle, edge_distance):
        self.max_ray_distance = 10
        self.ray_step = 0.1
        angle = self.theta + relative_angle
        dx = np.cos(angle)
        dy = np.sin(angle)
        dist = edge_distance
        while dist < self.max_ray_distance + edge_distance:
            px = self.x + dx * dist
            py = self.y + dy * dist
            for obs in self.obstacles:
                if point_in_obstacle(px, py, obs):
                    return dist
            dist += self.ray_step
        return self.max_ray_distance + edge_distance


def obstacle_corners(obs):
    x, y, w, h = obs
    return np.array([
        [x+w, y+h],
        [x+w, y],
        [x, y],
        [x, y+h],])
    
def get_axes(corners):
    axes = []
    for i in range(4):
        p1 = corners[i]
        p2 = corners[(i+1)%4]
        edge = p2 - p1
        normal = np.array([-edge[1], edge[0]])
        normal = normal / np.linalg.norm(normal)
        axes.append(normal)
    return axes

def project(corners, axis):
    dots = corners @ axis
    return np.min(dots), np.max(dots)
    
def overlap(min1, max1, min2, max2):
    return not (max1 < min2 or max2 < min1)

def check_collision(poly1, poly2):
    axes = get_axes(poly1) + get_axes(poly2)
    for axis in axes:
        min1, max1 = project(poly1, axis)
        min2, max2 = project(poly2, axis)
        if not overlap(min1, max1, min2, max2):
            return False
    return True

def point_in_obstacle(px, py, obs):
    ox, oy, w, h = obs
    return (ox <= px <= ox + w and oy <= py <= oy + h)

def ceil_to_decimal(num, digit):
    if num==0:
        return 0
    factor = 10 ** digit
    return math.ceil(num * factor)/factor

