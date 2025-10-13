import struct
import numpy as np
def load_mnist(images_path, labels_path):
    with open(images_path, 'rb') as f:
        magic, num_images, rows, cols = struct.unpack('>IIII', f.read(16))
        assert magic == 2051, "图像文件魔数错误"
        images = np.frombuffer(f.read(), dtype=np.uint8)
        images = images.reshape(num_images, rows*cols,1)
    with open(labels_path, 'rb') as f:
        magic, num_labels = struct.unpack('>II', f.read(8))
        assert magic == 2049, "标签文件魔数错误"
        assert num_images == num_labels, "图像和标签数量不匹配"
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return images/255.0, labels
if __name__ == '__main__':
    train_images, train_labels = load_mnist(
        'data/train-images.idx3-ubyte',
        'data/train-labels.idx1-ubyte'
    )
    test_images, test_labels = load_mnist(
        'data/t10k-images.idx3-ubyte',
        'data/t10k-labels.idx1-ubyte'
    )
    print(f"训练集图像：{train_images.shape}，标签：{train_labels.shape}")  # (60000, 28, 28), (60000,)
    print(f"测试集图像：{test_images.shape}，标签：{test_labels.shape}")  # (10000, 28, 28), (10000,)