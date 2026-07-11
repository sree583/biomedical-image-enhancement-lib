import numpy as np
import cv2
import matplotlib.pyplot as plt

class BiomedicalImageEnhancer:
    """
    A professional-grade image processing library designed to handle low-contrast,
    highly noisy cellular microscopy images and radiography scans.
    """
    def __init__(self, clip_limit=2.0, tile_grid_size=(8, 8)):
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size
        # Initialize the CLAHE (Contrast Limited Adaptive Histogram Equalization) engine
        self.clahe = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=self.tile_grid_size)
        print("[Library Initialization] BiomedicalImageEnhancer loaded with optimized clinical baselines.")

    def denoise_gaussian_noise(self, image, h=10, template_window=7, search_window=21):
        """
        Applies Non-Local Means Denoising to filter out heavy sensor noise 
        while strictly preserving structural cell/tissue edges.
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
            
        denoised = cv2.fastNlMeansDenoising(gray, None, h, template_window, search_window)
        return denoised

    def normalize_background(self, image, blur_sigma=15):
        """
        Eliminates uneven hardware illumination and shadow gradients using 
        a flat-field rolling-ball illumination background subtraction layer.
        """
        # Estimate the uneven background lighting using a large Gaussian kernel
        kernel_size = 2 * int(2 * blur_sigma) + 1
        background = cv2.GaussianBlur(image, (kernel_size, kernel_size), blur_sigma)
        
        # Subtract background illumination from the original image safely
        normalized = cv2.subtract(image, background)
        return cv2.normalize(normalized, None, 0, 255, cv2.NORM_MINMAX)

    def enhance_contrast(self, image):
        """
        Applies Adaptive Contrast Enhancement (CLAHE) to locally normalize 
        pixel intensities without over-amplifying background artifacts.
        """
        return self.clahe.apply(image)

    def execute_pipeline(self, image_path=None, synthetic_input=None):
        """
        Executes the complete production pipeline sequentially:
        Denoising -> Background Subtraction -> Local Contrast Enhancement.
        """
        if synthetic_input is not None:
            raw_img = synthetic_input
        else:
            raw_img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if raw_img is None:
                raise FileNotFoundError(f"Could not open or find the image at: {image_path}")

        print("\n🚀 Executing Library Pipeline Layers...")
        # Step 1: Filter out Gaussian noise
        denoised = self.denoise_gaussian_noise(raw_img)
        # Step 2: Remove uneven lighting
        flattened = self.normalize_background(denoised)
        # Step 3: Boost contrast of structural bounds
        enhanced = self.enhance_contrast(flattened)
        print("✅ Pipeline execution completed successfully.")
        
        return {
            "raw": raw_img,
            "denoised": denoised,
            "flattened": flattened,
            "final_enhanced": enhanced
        }

# =====================================================================
# INTEGRATION TEST & VERIFICATION SUITE
# =====================================================================
def generate_low_quality_phantom(shape=(256, 256)):
    """Generates a degraded biomedical imaging phantom with noise and poor light."""
    img = np.zeros(shape, dtype=np.uint8)
    np.random.seed(101)
    
    # Generate structural cellular/tissue masses
    for _ in range(8):
        cy, cx = np.random.randint(50, 200, size=2)
        cv2.circle(img, (cx, cy), np.random.randint(12, 25), 180, -1)
    
    # Degrade with an uneven linear lighting gradient shadow
    y, x = np.ogrid[:shape[0], :shape[1]]
    gradient = (x / shape[1]) * 80
    img = np.clip(img.astype(np.float32) + gradient, 0, 255).astype(np.uint8)
    
    # Degrade with severe sensor Gaussian noise
    noise = np.random.normal(0, 25, shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)

if __name__ == "__main__":
    # Create the degraded phantom image
    phantom_image = generate_low_quality_phantom()
    
    # Initialize the library
    enhancer = BiomedicalImageEnhancer()
    
    # Run the processing layers
    results = enhancer.execute_pipeline(synthetic_input=phantom_image)
    
    # Evaluate and display performance results
    print("\n📊 Calculating Library Enhancement Metrics...")
    raw_variance = np.var(results["raw"])
    enhanced_variance = np.var(results["final_enhanced"])
    print(f"-> Base Image Global Variance: {raw_variance:.2f}")
    print(f"-> Optimized Image Feature Variance (Contrast Score): {enhanced_variance:.2f}")

    # Plot the full library execution results
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    
    axes[0].imshow(results["raw"], cmap='gray')
    axes[0].set_title("1. Degraded Input (Noise + Shadow)")
    axes[0].axis('off')
    
    axes[1].imshow(results["denoised"], cmap='gray')
    axes[1].set_title("2. Non-Local Means Denoised")
    axes[1].axis('off')
    
    axes[2].imshow(results["flattened"], cmap='gray')
    axes[2].set_title("3. Background Normalization")
    axes[2].axis('off')
    
    axes[3].imshow(results["final_enhanced"], cmap='magma')
    axes[3].set_title("4. Final High-Contrast Library Output")
    axes[3].axis('off')
    
    plt.tight_layout()
    plt.show()
