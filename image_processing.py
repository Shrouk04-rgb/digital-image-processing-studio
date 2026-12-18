from PIL import Image
import numpy as np
from scipy import ndimage
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier

def add_salt_pepper_noise(image, amount=0.05):

    noisy = image.copy()

    random_values = np.random.random(image.shape)

    salt = random_values < amount / 2

    pepper = (
        (random_values >= amount / 2) &
        (random_values < amount)
    )

    noisy[salt] = 255
    noisy[pepper] = 0

    return noisy


def adjust_brightness(image, beta):

    result = image.astype(np.int16) + beta

    result = np.clip(result, 0, 255)

    return result.astype(np.uint8)


def apply_frequency_filter(f_shift, mask):
    # Apply the frequency mask
    filtered_frequency = f_shift * mask

    # Move frequencies back to their original positions
    f_ishift = np.fft.ifftshift(filtered_frequency)

    # Apply Inverse Fourier Transform
    filtered_image = np.fft.ifft2(f_ishift)

    # Get the real part of the image
    filtered_image = np.abs(filtered_image)

    return filtered_image


def average_filter(image):

    image = image.astype(np.float32)

    padded = np.pad(
        image,
        pad_width=1,
        mode='edge'
    )

    result = np.zeros_like(image)

    height, width = image.shape

    for i in range(height):
        for j in range(width):

            region = padded[i:i+3, j:j+3]

            result[i, j] = np.mean(region)

    return np.clip(result, 0, 255).astype(np.uint8)


def binary_thresholding(image, threshold=128):
    # Convert image to grayscale if needed
    if len(image.shape) == 3:
        image = grayscale_conversion(image)

    # Apply binary thresholding
    binary_image = np.where(image > threshold, 255, 0)

    return binary_image.astype(np.uint8)


def butterworth_high_pass_filter(image, cutoff, order=2):
    # Create Butterworth Low Pass Mask
    low_pass_mask = butterworth_low_pass_filter(
        image, cutoff, order
    )

    # Invert the mask
    high_pass_mask = 1 - low_pass_mask

    return high_pass_mask


def butterworth_low_pass_filter(image, cutoff, order=2):
    rows, cols = image.shape

    # Find frequency center
    crow, ccol = rows // 2, cols // 2

    # Create coordinate grids
    u = np.arange(rows) - crow
    v = np.arange(cols) - ccol
    U, V = np.meshgrid(v, u)

    # Calculate distance from center
    D = np.sqrt(U**2 + V**2)

    # Avoid division by zero
    D[crow, ccol] = 1e-10

    # Create Butterworth Low Pass Mask
    mask = 1 / (1 + (D / cutoff)**(2 * order))

    return mask


def contrast_stretching(image):

    min_val = np.min(image)
    max_val = np.max(image)

    if max_val == min_val:
        return image.copy()

    result = (image.astype(np.float32) - min_val)

    result = result / (max_val - min_val)

    result = result * 255

    return result.astype(np.uint8)


def edge_based_segmentation(image, threshold=80):
    # Convert to grayscale if needed
    if len(image.shape) == 3:
        image = grayscale_conversion(image)

    # Normalize image to uint8
    image = image.astype(np.uint8)

    # Apply Sobel Edge Detection
    edges = sobel_filter(image)

    # Create binary edge mask
    edge_mask = edges > threshold

    # Fill holes inside detected objects
    segmented_image = ndimage.binary_fill_holes(edge_mask)

    return segmented_image.astype(np.uint8) * 255


def fourier_transform(image):
    # Apply 2D Fourier Transform
    f_transform = np.fft.fft2(image)

    # Move low frequencies to the center
    f_shift = np.fft.fftshift(f_transform)

    # Calculate magnitude spectrum
    magnitude_spectrum = np.log(1 + np.abs(f_shift))

    return f_shift, magnitude_spectrum


def gamma_correction(image, gamma):

    normalized = image.astype(np.float32) / 255.0

    result = 255 * (normalized ** gamma)

    result = np.clip(result, 0, 255)

    return result.astype(np.uint8)


def gaussian_filter(image):

    kernel = np.array([
        [1, 2, 1],
        [2, 4, 2],
        [1, 2, 1]
    ], dtype=np.float32) / 16

    padded = np.pad(
        image.astype(np.float32),
        pad_width=1,
        mode='edge'
    )

    result = np.zeros(image.shape, dtype=np.float32)

    height, width = image.shape

    for i in range(height):
        for j in range(width):

            region = padded[i:i+3, j:j+3]

            result[i, j] = np.sum(region * kernel)

    return np.clip(result, 0, 255).astype(np.uint8)


def gaussian_high_pass_filter(image, cutoff):
    # Create Gaussian Low Pass Filter
    low_pass_mask = gaussian_low_pass_filter(image, cutoff)

    # Invert the mask to create High Pass Filter
    high_pass_mask = 1 - low_pass_mask

    return high_pass_mask


def gaussian_low_pass_filter(image, cutoff):
    rows, cols = image.shape

    # Find the center of the frequency domain
    crow, ccol = rows // 2, cols // 2

    # Create coordinate grids
    u = np.arange(rows) - crow
    v = np.arange(cols) - ccol

    U, V = np.meshgrid(v, u)

    # Calculate distance from the center
    D = np.sqrt(U**2 + V**2)

    # Create Gaussian Low Pass Filter
    mask = np.exp(-(D**2) / (2 * cutoff**2))

    return mask


def grayscale_conversion(image):
    # Check if image is already grayscale
    if len(image.shape) == 2:
        return image.copy()

    # Convert RGB to Grayscale
    gray = (
        0.299 * image[:, :, 0] +
        0.587 * image[:, :, 1] +
        0.114 * image[:, :, 2]
    )

    return gray.astype(np.uint8)


def ideal_high_pass_filter(image, radius):
    # Create the Low Pass Filter
    low_pass_mask = ideal_low_pass_filter(image, radius)

    # Invert the mask to get High Pass Filter
    high_pass_mask = 1 - low_pass_mask

    return high_pass_mask


def ideal_low_pass_filter(image, radius):
    rows, cols = image.shape

    # Find the center of the frequency domain
    crow, ccol = rows // 2, cols // 2

    # Create an empty filter mask
    mask = np.zeros((rows, cols), dtype=np.float32)

    # Allow frequencies inside the specified radius
    for i in range(rows):
        for j in range(cols):
            distance = np.sqrt((i - crow)**2 + (j - ccol)**2)

            if distance <= radius:
                mask[i, j] = 1

    return mask


def knn_color_segmentation(image, n_colors=3, k=5):

    if len(image.shape) == 2:
        image = np.stack([image] * 3, axis=-1)

    image = image[:, :, :3].astype(np.uint8)

    h, w = image.shape[:2]

    small_image = Image.fromarray(image).resize((256, 256))
    small_array = np.array(small_image)

    pixels = small_array.reshape(-1, 3)

    rng = np.random.default_rng(42)
    sample_indices = rng.choice(
        len(pixels),
        min(3000, len(pixels)),
        replace=False
    )

    sample_pixels = pixels[sample_indices]

    kmeans = KMeans(
        n_clusters=n_colors,
        random_state=42,
        n_init=3
    )

    labels = kmeans.fit_predict(sample_pixels)

    knn = KNeighborsClassifier(
        n_neighbors=min(k, len(sample_pixels)),
        algorithm="kd_tree",
        n_jobs=-1
    )

    knn.fit(sample_pixels, labels)

    segmented = np.empty(len(pixels), dtype=np.uint8)

    for start in range(0, len(pixels), 10000):
        end = min(start + 10000, len(pixels))
        segmented[start:end] = knn.predict(pixels[start:end])

    segmented = segmented.reshape(256, 256)

    # Convert labels into actual RGB colors
    colorized = kmeans.cluster_centers_[segmented]
    colorized = np.clip(colorized, 0, 255).astype(np.uint8)

    result = Image.fromarray(colorized).resize(
        (w, h),
        Image.Resampling.NEAREST
    )

    return np.array(result)


def laplacian_filter(image):

    kernel = np.array([
        [0, 1, 0],
        [1, -4, 1],
        [0, 1, 0]
    ], dtype=np.float32)

    padded = np.pad(
        image.astype(np.float32),
        pad_width=1,
        mode='edge'
    )

    result = np.zeros(image.shape, dtype=np.float32)

    height, width = image.shape

    for i in range(height):
        for j in range(width):

            region = padded[i:i+3, j:j+3]

            result[i, j] = np.sum(region * kernel)

    result = np.abs(result)

    max_value = np.max(result)

    if max_value > 0:
        result = (result / max_value) * 255

    return result.astype(np.uint8)


def median_filter(image):

    padded = np.pad(
        image,
        pad_width=1,
        mode='edge'
    )

    result = np.zeros_like(image)

    height, width = image.shape

    for i in range(height):
        for j in range(width):

            region = padded[i:i+3, j:j+3]

            result[i, j] = np.median(region)

    return result.astype(np.uint8)


def sharpen_filter(image):

    kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ], dtype=np.float32)

    padded = np.pad(
        image.astype(np.float32),
        pad_width=1,
        mode='edge'
    )

    result = np.zeros(image.shape, dtype=np.float32)

    height, width = image.shape

    for i in range(height):
        for j in range(width):

            region = padded[i:i+3, j:j+3]

            result[i, j] = np.sum(region * kernel)

    return np.clip(result, 0, 255).astype(np.uint8)


def sobel_filter(image):

    gx_kernel = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ], dtype=np.float32)

    gy_kernel = np.array([
        [-1, -2, -1],
        [0, 0, 0],
        [1, 2, 1]
    ], dtype=np.float32)

    padded = np.pad(
        image.astype(np.float32),
        pad_width=1,
        mode='edge'
    )

    gx = np.zeros(image.shape, dtype=np.float32)
    gy = np.zeros(image.shape, dtype=np.float32)

    height, width = image.shape

    for i in range(height):
        for j in range(width):

            region = padded[i:i+3, j:j+3]

            gx[i, j] = np.sum(region * gx_kernel)
            gy[i, j] = np.sum(region * gy_kernel)

    magnitude = np.sqrt(gx**2 + gy**2)

    max_value = np.max(magnitude)

    if max_value > 0:
        magnitude = (magnitude / max_value) * 255

    return magnitude.astype(np.uint8)


