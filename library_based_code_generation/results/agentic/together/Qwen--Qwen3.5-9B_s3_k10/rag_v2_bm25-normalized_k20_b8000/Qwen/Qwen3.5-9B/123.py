from manim import *

class Scene1(Scene):
    def construct(self):
        title = Title("Mathematical Transformations", font_size=72)
        equation = MathTex(r"\int_{-\infty}^{\infty} e^{-x^2} dx = \sqrt{\pi}")
        
        self.play(Write(title))
        self.wait(1)
        self.play(FadeOut(title))
        self.play(Write(equation))
        self.wait(1)
        self.play(FadeOut(equation))

class Scene2(Scene):
    def construct(self):
        grid = NumberPlane()
        grid_title = Title("Non-linear Grid Transformation", font_size=60)
        
        self.play(Write(grid_title))
        self.wait(1)
        self.play(grid_title.animate.shift(UP * 2))
        self.wait(1)
        self.play(grid.animate.apply_function(lambda p: p + np.array([p[0]**2, 0, 0])))
        self.wait(1)
        self.play(grid_title.animate.shift(UP * 4))

class Scene3(Scene):
    def construct(self):
        square = Square()
        def pointwise_func(p):
            return p + np.array([p[0], p[1], 0])
        
        self.play(Create(square))
        self.wait(1)
        self.play(square.animate.apply_function(pointwise_func))
        self.wait(1)

class Scene4(Scene):
    def construct(self):
        text = Text("Equation Display", font_size=60)
        equation = MathTex(r"a^2 + b^2 = c^2")
        
        self.play(Write(text))
        self.wait(1)
        self.play(Write(equation))
        self.wait(1)

class Scene5(Scene):
    def construct(self):
        square = Square()
        decimal = DecimalNumber(0, num_decimal_places=2, font_size=48)
        
        self.play(Create(square))
        self.play(Write(decimal))
        self.wait(1)
        
        for i in range(5):
            square.move_to(square.get_center() + np.array([i, 0, 0]))
            decimal.set_value(square.get_x())
            decimal.move_to(square.get_center())
            self.wait(0.5)

class Scene6(Scene):
    def construct(self):
        shapes = VGroup(*[Circle() for _ in range(5)])
        pi_symbol = MathTex(r"\pi", font_size=100)
        
        self.play(*[Create(s) for s in shapes])
        self.play(Write(pi_symbol))
        self.wait(1)
        
        for shape in shapes:
            self.play(shape.animate.rotate_about_origin(PI / 2))
        
        self.play(*[FadeOut(s) for s in shapes + [pi_symbol]])

class Scene7(Scene):
    def construct(self):
        triangle1 = Triangle(stroke_width=3, stroke_color=RED)
        triangle2 = Triangle(stroke_width=3, stroke_color=BLUE)
        triangle3 = Triangle(stroke_width=3, stroke_color=GREEN)
        
        self.play(Create(triangle1))
        self.play(Create(triangle2))
        self.play(Create(triangle3))
        self.wait(1)