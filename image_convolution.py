"""
Image Convolution Visualization with Manim

This script demonstrates a simple image convolution operation.
It shows the original image, the convolution kernel, and the result.
"""

from manim import Scene, Text, ImageMobject, VGroup, Square, Arrow, Write, FadeIn, GrowArrow, LEFT, RIGHT, UP, DOWN, ORIGIN, WHITE, GREEN, RED, GRAY, YELLOW
import numpy as np
from PIL import Image


class ImageConvolution(Scene):
    def construct(self):
        # Title
        title = Text("Image Convolution", font_size=48)
        title.to_edge(UP)
        self.play(Write(title))
        self.wait(1)

        # Create a simple test image (checkerboard pattern)
        # In practice, you can load your own image using ImageMobject
        image_array = self.create_test_image()

        # Display original image
        original_image = ImageMobject(image_array)
        original_image.scale(1.5)
        original_image.shift(LEFT * 3.5)

        original_label = Text("Original Image", font_size=24)
        original_label.next_to(original_image, DOWN, buff=0.3)

        self.play(FadeIn(original_image), Write(original_label))
        self.wait(1)

        # Define convolution kernel (edge detection)
        kernel = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]])

        # Display kernel as a visual grid (no LaTeX required)
        kernel_matrix = self.create_kernel_visualization(kernel)
        kernel_matrix.shift(RIGHT * 3.5)

        kernel_label = Text("Convolution Kernel", font_size=24)
        kernel_label.next_to(kernel_matrix, UP, buff=0.3)

        kernel_description = Text("Edge Detection", font_size=18, color=YELLOW)
        kernel_description.next_to(kernel_matrix, DOWN, buff=0.3)

        self.play(FadeIn(kernel_matrix), Write(kernel_label), Write(kernel_description))
        self.wait(1)

        # Apply convolution
        result_array = self.apply_convolution(image_array, kernel)

        # Display result
        result_image = ImageMobject(result_array)
        result_image.scale(1.5)
        result_image.shift(DOWN * 2.5)

        result_label = Text("Convolved Image", font_size=24)
        result_label.next_to(result_image, DOWN, buff=0.3)

        # Animate the convolution process
        convolution_arrow = Arrow(original_image.get_bottom() + DOWN * 0.5, result_image.get_top() + UP * 0.5, color=GREEN, buff=0.1)

        convolution_text = Text("Convolution", font_size=20, color=GREEN)
        convolution_text.next_to(convolution_arrow, RIGHT, buff=0.2)

        self.play(GrowArrow(convolution_arrow), Write(convolution_text))
        self.wait(0.5)

        self.play(FadeIn(result_image), Write(result_label))
        self.wait(2)

        # Highlight the kernel operation
        self.play(kernel_description.animate.set_color(YELLOW))
        self.wait(1)

        # Final pause
        self.wait(2)

    def create_kernel_visualization(self, kernel):
        """Create a visual representation of the kernel without LaTeX"""
        cell_size = 0.4
        spacing = 0.05
        total_size = 3 * cell_size + 2 * spacing

        kernel_group = VGroup()

        # Create grid of cells
        for i in range(3):
            for j in range(3):
                value = kernel[i][j]

                # Create cell background
                cell = Square(side_length=cell_size, stroke_width=2, stroke_color=WHITE)
                cell.move_to(((j - 1) * (cell_size + spacing), (1 - i) * (cell_size + spacing), 0))

                # Color based on value
                if value > 0:
                    cell.set_fill(GREEN, opacity=0.3)
                elif value < 0:
                    cell.set_fill(RED, opacity=0.3)
                else:
                    cell.set_fill(GRAY, opacity=0.2)

                # Add text label
                text = Text(f"{value:.0f}", font_size=20)
                text.move_to(cell.get_center())

                cell_group = VGroup(cell, text)
                kernel_group.add(cell_group)

        return kernel_group

    def create_test_image(self, size=64):
        """Create a simple test image (checkerboard pattern)"""
        image = np.zeros((size, size, 3), dtype=np.uint8)

        # Create checkerboard pattern
        square_size = size // 8
        for i in range(8):
            for j in range(8):
                if (i + j) % 2 == 0:
                    image[i * square_size : (i + 1) * square_size, j * square_size : (j + 1) * square_size] = [255, 255, 255]  # White
                else:
                    image[i * square_size : (i + 1) * square_size, j * square_size : (j + 1) * square_size] = [100, 100, 100]  # Gray

        return image

    def apply_convolution(self, image, kernel):
        """Apply convolution to the image"""
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = np.mean(image, axis=2)
        else:
            gray = image

        # Normalize to 0-1 range
        gray = gray.astype(np.float32) / 255.0

        # Get image dimensions
        h, w = gray.shape
        kh, kw = kernel.shape

        # Calculate padding
        pad_h = kh // 2
        pad_w = kw // 2

        # Pad the image
        padded = np.pad(gray, ((pad_h, pad_h), (pad_w, pad_w)), mode="edge")

        # Apply convolution
        result = np.zeros_like(gray)
        for i in range(h):
            for j in range(w):
                result[i, j] = np.sum(padded[i : i + kh, j : j + kw] * kernel)

        # Normalize result to 0-255 range
        result = np.clip(result, 0, 1)
        result = (result * 255).astype(np.uint8)

        # Convert back to RGB
        result_rgb = np.stack([result, result, result], axis=2)

        return result_rgb


class ImageConvolutionWithCustomImage(Scene):
    """
    Alternative version that loads an image from file.
    To use this, place an image file (e.g., 'test_image.png') in the same directory.
    """

    def construct(self):
        # Title
        title = Text("Image Convolution", font_size=48)
        title.to_edge(UP)
        self.play(Write(title))
        self.wait(1)

        # Try to load image from file (if it exists)
        # Otherwise, create a test image
        try:
            image_mobject = ImageMobject("test_image.png")
        except:
            # Create test image if file doesn't exist
            image_array = self.create_test_image()
            image_mobject = ImageMobject(image_array)

        image_mobject.scale(1.2)
        image_mobject.shift(LEFT * 3)

        original_label = Text("Original", font_size=24)
        original_label.next_to(image_mobject, DOWN, buff=0.3)

        self.play(FadeIn(image_mobject), Write(original_label))
        self.wait(1)

        # Define different kernels
        kernels = {"Edge Detection": np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]]), "Blur": np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 16.0, "Sharpen": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])}

        # Display kernel options
        kernel_name = "Edge Detection"
        kernel = kernels[kernel_name]

        kernel_matrix = self.create_kernel_visualization(kernel)
        kernel_matrix.scale(0.8)
        kernel_matrix.shift(RIGHT * 3 + UP * 1)

        kernel_label = Text(f"Kernel: {kernel_name}", font_size=20)
        kernel_label.next_to(kernel_matrix, UP, buff=0.2)

        self.play(FadeIn(kernel_matrix), Write(kernel_label))
        self.wait(1)

        # Show result (conceptual - actual convolution would require image processing)
        result_text = Text("Convolved Result", font_size=24, color=GREEN)
        result_text.shift(DOWN * 2)

        arrow = Arrow(image_mobject.get_bottom() + DOWN * 0.3, result_text.get_top() + UP * 0.3, color=GREEN)

        self.play(GrowArrow(arrow), Write(result_text))
        self.wait(2)

    def create_kernel_visualization(self, kernel):
        """Create a visual representation of the kernel without LaTeX"""
        cell_size = 0.4
        spacing = 0.05

        kernel_group = VGroup()

        # Create grid of cells
        for i in range(3):
            for j in range(3):
                value = kernel[i][j]

                # Create cell background
                cell = Square(side_length=cell_size, stroke_width=2, stroke_color=WHITE)
                cell.move_to(((j - 1) * (cell_size + spacing), (1 - i) * (cell_size + spacing), 0))

                # Color based on value
                if value > 0:
                    cell.set_fill(GREEN, opacity=0.3)
                elif value < 0:
                    cell.set_fill(RED, opacity=0.3)
                else:
                    cell.set_fill(GRAY, opacity=0.2)

                # Add text label
                text = Text(f"{value:.1f}", font_size=18)
                text.move_to(cell.get_center())

                cell_group = VGroup(cell, text)
                kernel_group.add(cell_group)

        return kernel_group

    def create_test_image(self, size=64):
        """Create a simple test image"""
        image = np.zeros((size, size, 3), dtype=np.uint8)
        square_size = size // 8
        for i in range(8):
            for j in range(8):
                if (i + j) % 2 == 0:
                    image[i * square_size : (i + 1) * square_size, j * square_size : (j + 1) * square_size] = [255, 255, 255]
                else:
                    image[i * square_size : (i + 1) * square_size, j * square_size : (j + 1) * square_size] = [100, 100, 100]
        return image
