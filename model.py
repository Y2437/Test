
from abc import ABC, abstractmethod
from loadmnist import *
from actfun import *

eta = 0.1 # learning rate
patch_size = 1

train_images, train_labels = load_mnist(
    'data/train-images.idx3-ubyte',
    'data/train-labels.idx1-ubyte'
)
test_images, test_labels = load_mnist(
    'data/t10k-images.idx3-ubyte',
    'data/t10k-labels.idx1-ubyte'
)
img_mini_patches = np.array(np.array_split(train_images, train_images.shape[0] // patch_size))
lab_mini_patches = np.array(np.array_split(train_labels, train_labels.shape[0] // patch_size))


class Model:
    def __init__(self,inputs_size=784, outputs_size=10, hidden_size=32, layer_nums=3,init_from_pre=True):
        self.layers=[]
        assert layer_nums != 0
        self.inputs_size = inputs_size
        self.outputs_size = outputs_size
        self.hidden_size = hidden_size
        self.layer_nums = layer_nums
        self.out_layer=OutputLayer(hidden_size, outputs_size)
        self.layers.append(HiddenLayer(inputs_size, hidden_size))
        for _ in range(layer_nums - 1):
            self.layers.append(HiddenLayer(hidden_size, hidden_size))
        if init_from_pre:
            self.load_trained_params()
    def train(self):
        _=0
        for img_patch, lab_patch in zip(img_mini_patches, lab_mini_patches):
            # print("正在训练第"+str(_)+"个patch,总共"+str(train_images.shape[0] // patch_size)+"个")
            _+=1
            for img, lab in zip(img_patch, lab_patch):
                a = img
                for layer in self.layers:
                    layer.reset_sum_gra()
                    a = layer.update_output(a)
                self.out_layer.update_output(a)
                self.out_layer.reset_sum_gra()


                d=self.out_layer.update_delta(lab)
                self.out_layer.add_gra(self.layers[-1].get_output())
                tw=self.out_layer.get_turned_weight()
                for i in range(self.layer_nums - 1,0, -1):
                    d = self.layers[i].update_delta(d,tw)
                    tw = self.layers[i].get_turned_weight()
                    self.layers[i].add_gra(self.layers[i-1].get_output())
                self.layers[0].update_delta(d,tw)
                self.layers[0].add_gra(img)
            self.out_layer.update_weights_and_bias(len(img_patch))
            for layer in self.layers:
                layer.update_weights_and_bias(len(img_patch))
    def load_trained_params(self):
        loaded_data = np.load("trained_weights_and_bias_32_3_1.npy", allow_pickle=True)
        if isinstance(loaded_data, np.ndarray) and loaded_data.dtype == "object":
            loaded_dict = loaded_data.item()
        else:
            loaded_dict = loaded_data
        for i in range(self.layer_nums):
            self.layers[i].set_weights_and_bias(loaded_dict[f"layer_{i}"])
        self.out_layer.set_weights_and_bias(loaded_dict[f"layer_{self.layer_nums}"])
    def save_trained_params(self):
        trained_params = {}
        for i in range(self.layer_nums):
            layer_name = f"layer_{i}"
            trained_params[layer_name] = (self.layers[i].get_weights(), self.layers[i].get_bias())
        trained_params[f"layer_{self.layer_nums}"] = (self.out_layer.get_weights(), self.out_layer.get_bias())
        np.save('trained_weights_and_bias_32_3_1.npy', trained_params)
    def get_output(self,img):
        a=img
        for layer in self.layers:
            a=layer.update_output(a)
        a=self.out_layer.update_output(a)
        return a
    def evaluate(self,img_set,lab_set):
        cel=0.0
        for img,lab in zip(img_set,lab_set):
            a=img
            for layer in self.layers:
                a=layer.update_output(a)
            a=self.out_layer.update_output(a)
            if a.argmax()==lab:
                cel+=1
        return cel/len(img_set)*100

class BaseLayer(ABC):
    def __init__(self, in_size, out_size):
        self.in_size = in_size
        self.out_size = out_size
        self.is_training = True
        self.weights = np.random.randn(out_size, in_size).astype(np.float64)
        self.bias = np.random.normal(size=(out_size,1)).astype(np.float64)
        self.delta= np.zeros((out_size,1)).astype(np.float64)
        self.weighted_sum = np.zeros((out_size, 1)).astype(np.float64)
        self.gra_weights = np.zeros((out_size, in_size)).astype(np.float64)
        self.gra_b_sum = np.zeros((out_size,1)).astype(np.float64)
        self.gra_w_sum = np.zeros((out_size,in_size)).astype(np.float64)
        self.output = np.zeros((out_size,1)).astype(np.float64)
    def reset_sum_gra(self):
        self.gra_b_sum.fill(0.0)
        self.gra_w_sum.fill(0.0)
    def set_weights_and_bias(self,dic):
        self.weights,self.bias =dic
    def get_weights(self):
        return self.weights
    def get_bias(self):
        return self.bias
    def get_turned_weight(self):
        return np.transpose(self.weights)
    def update_weights_and_bias(self,patch_len):
        self.weights -= self.gra_w_sum/patch_len * eta
        self.bias -= self.gra_b_sum/patch_len * eta
    def get_output(self):
        return self.output
    def get_delta(self):
        return self.delta
    def add_gra(self, pre_output):
        self.gra_w_sum+=self.delta.dot(np.transpose(pre_output))
        self.gra_b_sum+=self.delta
    @abstractmethod
    def update_delta(self, **kwargs):
        pass
    @abstractmethod
    def update_output(self,inputs):
        pass
class HiddenLayer(BaseLayer):
    def __init__(self, in_size, out_size):
        super().__init__(in_size, out_size)
    def update_output(self, inputs):
        self.weighted_sum = self.weights.dot(inputs) + self.bias
        self.output = sigmoid(self.weighted_sum)
        return self.output
    def update_delta(self, post_delta, post_turned_weights):
        self.delta = post_turned_weights.dot(post_delta) * self.output * (1 - self.output)
        return self.delta
class OutputLayer(BaseLayer):
    def __init__(self, in_size, out_size):
        super().__init__(in_size, out_size)
    def update_output(self, inputs):
        self.weighted_sum = self.weights.dot(inputs) + self.bias
        self.output = softmax(self.weighted_sum)
        return self.output
    # def update_delta(self, label):
    #     y=np.zeros((self.out_size,1))
    #     y[label]=1
    #     self.delta = self.output-y
    #     return self.delta
    def update_delta(self, label):
        self.delta = self.output.copy()
        self.delta[label] -=1
        return self.delta


if __name__ == '__main__':

    # print("="*50)
    # print("npy文件整体结构：参数字典（共 {} 层）".format(len(loaded_dict)))
    # print("="*50)
    #
    # for layer_key, (weights, bias) in loaded_dict.items():
    #     print(f"\n【{layer_key}】")
    #     # 显示权重信息
    #     print(f"  权重(weights)：")
    #     print(f"    - 形状：{weights.shape}")  # 关键：看是否符合层的输入输出尺寸
    #     print(f"    - 数据类型：{weights.dtype}")
    #     print(f"    - 数值范围：{weights.min():.4f} ~ {weights.max():.4f}")  # 看参数是否合理
    #     print(f"    - 均值：{weights.mean():.4f}")  # 看参数是否偏离合理范围（如接近0）
    #     # 显示偏置信息
    #     print(f"  偏置(bias)：")
    #     print(f"    - 形状：{bias.shape}")
    #     print(f"    - 数值范围：{bias.min():.4f} ~ {bias.max():.4f}")
    #     print(f"    - 均值：{bias.mean():.4f}")
    #     print("-"*30)
    #
    #
    # for i in range(20):
    MODEL = Model(init_from_pre=False)
    MODEL.train()
    MODEL.save_trained_params()
    print(str(MODEL.evaluate(test_images,test_labels))+"%")
    eta*=0.95
    print(eta)