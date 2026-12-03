from manim import *

class Scene1(Scene):
    def construct(self):
        title = Text("Mathematical Transformations", font_size=48)
        equation = MathTex(r"\int_{-\infty}^{\infty} e^{-x^2} dx = \sqrt{\pi}")
        
        self.play(Write(title))
        self.play(Write(equation))
        self.wait(1)
        self.play(Transform(title, Text("Grid Visualization", font_size=48)))
        self.play(FadeOut(equation))
        
        grid = NumberPlane((-10, 10), (-10, 10))
        grid_title = Text("Non-linear Function", font_size=36)
        
        self.play(Create(grid))
        self.play(Write(grid_title))
        self.wait(1)
        
        def non_linear_func(point):
            x, y = point
            return np.array([x, y + x**2])
        
        grid.set_submobjects([
            grid.get_lines(x=x, y=y) for x in range(-10, 11) for y in range(-10, 11)
        ])
        
        self.play(grid.animate.apply_function(non_linear_func))
        self.play(grid_title.animate.shift(UP * 2))

class Scene2(Scene):
    def construct(self):
        square = Square(side_length=2, color=BLUE)
        circle = Circle(radius=1, color=BLUE)
        
        self.play(Create(square))
        self.play(Transform(square, circle))
        self.play(FadeOut(square))

class Scene3(Scene):
    def construct(self):
        square = Square(side_length=2, color=GREEN)
        
        def pointwise_func(point):
            x, y = point
            return np.array([x * 2, y * 0.5])
        
        self.play(Create(square))
        self.play(square.animate.apply_function(pointwise_func))

class Scene4(Scene):
    def construct(self):
        text = Text("Equation Display", font_size=48)
        equation = MathTex(r"a^2 + b^2 = c^2")
        
        self.play(Write(text))
        self.play(Write(equation))
        self.wait(2)

class Scene5(Scene):
    def construct(self):
        square = Square(side_length=2, color=YELLOW)
        decimal = DecimalNumber(0, color=RED)
        
        self.play(Create(square))
        self.play(Write(decimal))
        
        for i in range(10):
            square.shift(RIGHT)
            decimal.set_value(i)
            decimal.move_to(square.get_center())
            self.wait(0.5)

class Scene6(Scene):
    def construct(self):
        shapes = VGroup(*[Circle(radius=0.5, color=WHITE) for _ in range(5)])
        pi_symbol = MathTex(r"\pi", font_size=72)
        
        self.play(Create(shapes), Write(pi_symbol))
        
        def spiral_func(point):
            angle = np.arctan2(point[1], point[0])
            radius = np.sqrt(point[0]**2 + point[1]**2)
            return np.array([
                radius * np.cos(angle + 0.5),
                radius * np.sin(angle + 0.5)
            ])
        
        self.play(shapes.animate.apply_function(spiral_func))
        self.play(FadeOut(shapes), FadeOut(pi_symbol))

class Scene7(Scene):
    def construct(self):
        triangle1 = Triangle(color=BLUE, line_joints="round")
        triangle2 = Triangle(color=GREEN, line_joints="curved")
        triangle3 = Triangle(color=RED, line_joints="bevel")
        
        self.play(Create(triangle1))
        self.play(Create(triangle2))
        self.play(Create(triangle3))
        self.wait(2)