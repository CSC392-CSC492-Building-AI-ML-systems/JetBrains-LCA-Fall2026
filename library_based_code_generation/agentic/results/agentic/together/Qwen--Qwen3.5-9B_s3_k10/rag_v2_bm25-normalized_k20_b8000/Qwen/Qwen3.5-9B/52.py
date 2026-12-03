import sys
from vispy import app, scene
from vispy.visuals.transforms import MatrixTransform
from vispy.scene import Visual3D
from vispy import geometry
from vispy.util import keys
import numpy as np
import time
import math

# GLSL Shaders
VERTEX_SHADER = """
#version 140
uniform mat4 u_matrix;
uniform float u_time;
uniform float u_life;
uniform float u_gravity;
uniform float u_spread;
uniform float u_color_speed;
attribute vec3 a_position;
attribute vec3 a_velocity;
attribute vec3 a_color;
varying vec3 v_color;
varying float v_life;
varying float v_time;

void main() {
    vec3 pos = a_position;
    vec3 vel = a_velocity;
    
    // Simple physics simulation
    vel.y -= u_gravity * u_time;
    pos += vel * u_time;
    
    // Fade out
    v_life = u_life - u_time;
    v_time = u_time;
    
    if (v_life <= 0.0) {
        gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
        discard;
    }
    
    v_color = a_color;
    
    gl_Position = u_matrix * vec4(pos, 1.0);
}
"""

FRAGMENT_SHADER = """
#version 140
precision highp float;
varying vec3 v_color;
varying float v_life;
varying float v_time;

void main() {
    float alpha = v_life / 1.0;
    if (alpha <= 0.0) discard;
    
    // Add some pulsing effect
    float pulse = sin(v_time * 10.0) * 0.5 + 0.5;
    v_color *= (1.0 + pulse * 0.5);
    
    gl_FragColor = vec4(v_color, alpha);
}
"""

class FireworkVisual(Visual3D):
    def __init__(self, parent=None):
        super(FireworkVisual, self).__init__(parent=parent)
        self._init_buffers()
        self._init_program()
        self._init_data()
        
    def _init_buffers(self):
        self._pos = None
        self._vel = None
        self._col = None
        
    def _init_program(self):
        self._prog = scene.programs.Program(
            vertex_shader=VERTEX_SHADER,
            fragment_shader=FRAGMENT_SHADER
        )
        
    def _init_data(self):
        # Initial data for a single particle
        self._particles = []
        self._max_particles = 1000
        
    def add_explosion(self, x, y, color, count=100):
        # Create new particles
        positions = np.zeros((count, 3), dtype=np.float32)
        velocities = np.zeros((count, 3), dtype=np.float32)
        colors = np.zeros((count, 3), dtype=np.float32)
        
        for i in range(count):
            positions[i] = [x, y, 0]
            # Random direction
            theta = np.random.uniform(0, 2 * np.pi)
            phi = np.random.uniform(0, np.pi)
            speed = np.random.uniform(50, 150)
            
            velocities[i, 0] = speed * np.sin(phi) * np.cos(theta)
            velocities[i, 1] = speed * np.sin(phi) * np.sin(theta)
            velocities[i, 2] = speed * np.cos(phi)
            
            # Color variation
            base_color = np.array(color, dtype=np.float32)
            colors[i] = base_color * (0.5 + np.random.random() * 0.5)
            
        self._particles.append({
            'positions': positions,
            'velocities': velocities,
            'colors': colors,
            'life': 1.0,
            'gravity': 9.8,
            'spread': 0.1,
            'color_speed': 0.1
        })
        
    def update(self, dt):
        # Update all active explosions
        active_explosions = []
        
        for explosion in self._particles:
            explosion['life'] -= dt
            if explosion['life'] <= 0:
                continue
                
            active_explosions.append(explosion)
            
            # Update positions
            positions = explosion['positions']
            velocities = explosion['velocities']
            
            for i in range(len(positions)):
                # Apply gravity
                velocities[i, 1] -= explosion['gravity'] * dt
                
                # Update position
                positions[i] += velocities[i] * dt
                
                # Add some turbulence
                positions[i, 0] += np.random.normal(0, 0.1) * dt
                positions[i, 2] += np.random.normal(0, 0.1) * dt
                
        self._particles = active_explosions
        
    def set_data(self):
        if not self._particles:
            return
            
        # Combine all data
        all_positions = []
        all_velocities = []
        all_colors = []
        
        for explosion in self._particles:
            all_positions.append(explosion['positions'])
            all_velocities.append(explosion['velocities'])
            all_colors.append(explosion['colors'])
            
        if not all_positions:
            return
            
        positions = np.vstack(all_positions)
        velocities = np.vstack(all_velocities)
        colors = np.vstack(all_colors)
        
        # Update VBO
        self._pos = positions
        self._vel = velocities
        self._col = colors
        
        self._prog['a_position'] = positions
        self._prog['a_velocity'] = velocities
        self._prog['a_color'] = colors
        
        # Update uniforms
        self._prog['u_time'] = 0.0
        self._prog['u_life'] = 1.0
        self._prog['u_gravity'] = 9.8
        self._prog['u_spread'] = 0.1
        self._prog['u_color_speed'] = 0.1
        
    def get_vertices(self):
        if self._pos is None:
            return geometry.zeros((0, 3))
        return self._pos
        
    def get_indices(self):
        if self._pos is None:
            return geometry.zeros((0, 3))
        return geometry.zeros((0, 3))

class Canvas(app.Canvas):
    def __init__(self):
        super(Canvas, self).__init__(size=(800, 600))
        self._init_scene()
        self._init_simulation()
        self._init_timer()
        
    def _init_scene(self):
        self._view = scene.SceneCanvas(keys='interactive', show=True)
        self._view.camera = scene.PerspectiveCamera(fov=60, aspect=800/600, position=(0, 0, 500))
        self._view.camera.center = (0, 0, 0)
        self._view.camera.up = (0, 1, 0)
        
        self._grid = scene.Scene()
        self._view.add(self._grid)
        
        self._visual = FireworkVisual()
        self._grid.add(self._visual)
        
    def _init_simulation(self):
        self._explosions = []
        self._current_time = 0.0
        self._last_explosion_time = 0.0
        
    def _init_timer(self):
        self._timer = app.Timer('frame', connect=self._on_timer)
        self._timer.start()
        
    def _on_timer(self, event):
        self._current_time += event.dt.total_seconds()
        
        # Create new explosion every 0.5 seconds
        if self._current_time - self._last_explosion_time >= 0.5:
            self._create_explosion()
            self._last_explosion_time = self._current_time
            
        # Update visual
        self._visual.update(event.dt.total_seconds())
        self._visual.set_data()
        
        self._view.update()
        
    def _create_explosion(self):
        # Random position
        x = np.random.uniform(-200, 200)
        y = np.random.uniform(-100, 100)
        
        # Random color
        r = np.random.uniform(0, 1)
        g = np.random.uniform(0, 1)
        b = np.random.uniform(0, 1)
        
        self._visual.add_explosion(x, y, [r, g, b], count=100)
        
    def on_resize(self, event):
        self._view.camera.aspect = event.width / event.height
        self._view.camera.update()
        
    def on_mouse_press(self, event):
        if event.button == keys.LEFT:
            self._create_explosion()
            
    def on_mouse_move(self, event):
        if event.button == keys.LEFT: