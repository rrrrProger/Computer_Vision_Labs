import math

import numpy as np
import torch
from torch.nn.modules import padding
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from torchvision.transforms import Grayscale
from torchvision.transforms.v2 import GaussianBlur


def show_before_after(original, convolved, color, title1="Original", title2="Convolved"):
    original = original.permute(1, 2, 0).numpy()
    convolved = convolved.permute(1, 2, 0).numpy()

    fig, axs = plt.subplots(1, 2, figsize=(10, 10))

    axs[0].imshow(original)
    axs[0].set_title(title1)
    axs[0].axis("off")

    axs[1].imshow(convolved, cmap=color)
    axs[1].set_title(title2)
    axs[1].axis("off")

    plt.tight_layout()
    plt.show()

def output_shape_calc(image, kernel, padding, stride):
    h, w = image.shape[-2], image.shape[-1]
    k_h, k_w = kernel.shape[-2], kernel.shape[-1]

    h_out = (h - k_h - 2 * padding[1]) // stride[1] +1
    w_out = (w - k_w - 2 * padding[0]) // stride[0] +1

    return h_out,w_out

def convolution(image, kernel, padding, stride):
    out_h, out_w = output_shape_calc(image, kernel, padding, stride)
    out_h, out_w = out_h.int(), out_w.int()

    output_mat = torch.zeros(3, out_h.int(), out_w.int())

    kw = kernel.shape[0]
    kh = kernel.shape[1]

    pw = padding[0].int()
    ph = padding[1].int()

    sw = stride[0].int()
    sh = stride[1].int()

    padded = torch.nn.functional.pad(image, (pw, pw, ph, ph))

    for c in range(3):
        for i in range(out_h):
            for j in range(out_w):
                r0 = i * sh
                c0 = j * sw

                img_patch = padded[c, r0: r0 + kh, c0: c0 + kw]
                kernel_patch = kernel[c]

                if img_patch.shape == kernel_patch.shape:
                    output_mat[c][i][j] = torch.sum(
                        img_patch * kernel_patch
                    )

    return output_mat


class MinMaxNormalizePerChannel:
    def __call__(self, tensor: torch.Tensor):
        tensor = tensor.float()

        mins = tensor.view(tensor.shape[0], -1).min(dim=1)[0][:, None, None]
        maxs = tensor.view(tensor.shape[0], -1).max(dim=1)[0][:, None, None]


        return (tensor - mins) / (maxs - mins + 1e-8)

class Normalize:
    def __call__(self, tensor: torch.Tensor):
        tensor = tensor.float()

        mean = tensor.mean(dim=(1, 2), keepdim=True)
        std = tensor.std(dim=(1, 2), keepdim=True)

        return (tensor - mean) / (std + 1e-8)

class SobelTransform:

    def __call__(self, tensor: torch.Tensor):
        sobel_x = torch.tensor([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ], dtype=torch.float32)

        sobel_y = torch.tensor([
            [-1, -2, -1],
            [0, 0, 0],
            [1, 2, 1]
        ], dtype=torch.float32)

        out_h, out_w = output_shape_calc(tensor, sobel_x, padding=(0,0), stride=(1,1))
        sh, sw = 1, 1
        kh, kw = 3, 3

        output_mat = torch.zeros(1, out_h, out_w)

        for i in range(out_h):
            for j in range(out_w):
                r0 = i * sh
                c0 = j * sw

                img_patch = tensor[0, r0: r0 + kh, c0: c0 + kw]

                if img_patch.shape == sobel_x.shape:
                    sob_x_res = torch.sum(
                        img_patch * sobel_x
                    )
                    sob_y_res = torch.sum(
                        img_patch * sobel_y
                    )

                    magnitude = math.sqrt(sob_x_res * sob_x_res + sob_y_res * sob_y_res)
                    res_pixel = 255

                    if magnitude > 0.1:
                        res_pixel = 0

                    output_mat[0][i][j] = res_pixel

        return output_mat


# Define the filter
edge_detection_kernel = torch.tensor([[[-1., -1., -1.],
         [-1.,  8., -1.],
         [-1., -1., -1.]],

        [[-1., -1., -1.],
         [-1.,  8., -1.],
         [-1., -1., -1.]],

        [[-1., -1., -1.],
         [-1.,  8., -1.],
         [-1., -1., -1.]]
], dtype=torch.float32)

box_filter_kernel = torch.tensor(
[[[1/9, 1/9, 1/9],
      [1/9, 1/9, 1/9],
      [1/9, 1/9, 1/9]],

     [[1/9, 1/9, 1/9],
      [1/9, 1/9, 1/9],
      [1/9, 1/9, 1/9]],

     [[1/9, 1/9, 1/9],
      [1/9, 1/9, 1/9],
      [1/9, 1/9, 1/9]]
], dtype=torch.float32)

unshapring_kernel = torch.tensor(
    [[[1/9, 1/9, 1/9],
      [1/9, 1/9, 1/9],
      [1/9, 1/9, 1/9]],

     [[1/9, 1/9, 1/9],
      [1/9, 1/9, 1/9],
      [1/9, 1/9, 1/9]],

     [[1/9, 1/9, 1/9],
      [1/9, 1/9, 1/9],
      [1/9, 1/9, 1/9]]
], dtype=torch.float32
)

# Define the bias
bias = torch.tensor([5], dtype=torch.float32)

padding = torch.tensor(
    (2,2), dtype=torch.float32
)

stride = torch.tensor(
    (3,3), dtype=torch.float32
)



image = Image.open('iceland.jpg')

transform = transforms.Compose([
    transforms.PILToTensor(),
    Normalize(),
    MinMaxNormalizePerChannel()
])

sobel_transform = transforms.Compose([
    transforms.PILToTensor(),
    MinMaxNormalizePerChannel(),
    GaussianBlur(kernel_size=(7, 13), sigma=(9, 11)),
    Grayscale(num_output_channels=1),
    SobelTransform()
])

img_tensor = transform(image)
img_sobel = sobel_transform(image)

conv_image = convolution(img_tensor, edge_detection_kernel, padding, stride)

# show_before_after(img_tensor, conv_image, color="rgb")

show_before_after(img_tensor, img_sobel, color="gray")
