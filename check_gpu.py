import torch

print("PyTorch:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

    x = torch.rand(3, 3).cuda()
    print("Tensor Device:", x.device)
else:
    print("GPU NOT AVAILABLE")