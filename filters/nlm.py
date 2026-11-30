
import cv2


def apply_nlm(
    img,
    h=10,
    h_color=10,
    template_window_size=7,
    search_window_size=21
):
    """
    Apply Non-Local Means denoising to a color image.

    Parameters:
        img: Input BGR image
        h: Luminance denoising strength
        h_color: Color component denoising strength
        template_window_size: Template patch size
        search_window_size: Search area size

    Returns:
        Denoised BGR image
    """

    if img is None:
        raise ValueError("Input image is empty.")

    return cv2.fastNlMeansDenoisingColored(
        img,
        None,
        h,
        h_color,
        template_window_size,
        search_window_size
    )
