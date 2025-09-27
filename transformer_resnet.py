import numpy as np
import tensorflow as tf
import keras
#from tensorflow.python import keras
#from tensorflow.python.keras import layers
from keras import layers
from keras.callbacks import TensorBoard
from keras.layers import LayerNormalization,Conv2D,BatchNormalization,Activation,Dense,GlobalAveragePooling2D
from keras.callbacks import EarlyStopping,ReduceLROnPlateau
#from tensorflow.python.keras.layers import LayerNormalization
import tensorflow_addons as tfa
import gc
# from tensorflow.keras.layers.experimental import preprocessing
#from keras.layers.experimental import preprocessing
import os
import anndata as ad
from tensorflow.python.ops.numpy_ops import np_config
np_config.enable_numpy_behavior()
from resnet50_model import ResNet50Model

def dir_to_class(y_dir, class_num):
    """
    y_dir:每个采样点坐标与其所属细胞的细胞核中心坐标的横纵坐标差值
    class_num:将360°分成class_num份,每份方向用一个数字标签表示
    这个函数的作用就是为每一个采样点生成一个16维的数组,一个值是1,其余是0,表示采样点到细胞核的方向,负采样点是16维的零向量

    """
    y_dir_class = []
    for i in range(len(y_dir)):
        x, y = y_dir[i]
        if x == -9999:
            y_vec = np.zeros(class_num)
            y_dir_class.append(y_vec)
        else:
            if y == 0 and x > 0:
                deg = np.arctan(float('inf'))
            elif y == 0 and x < 0:
                deg = np.arctan(-float('inf'))
            elif y == 0 and x == 0:
                deg = np.arctan(0)
            else:
                deg = np.arctan((x/y))
            if (x > 0 and y < 0) or (x <= 0 and y < 0):
                deg += np.pi
            elif x < 0 and y >= 0:
                deg += 2 * np.pi
            cla = int(deg / (2 * np.pi / class_num))
            y_vec = np.zeros(class_num)
            y_vec[cla] = 1
            y_dir_class.append(y_vec)
    return np.array(y_dir_class)

def bilenear_pooling(x,y):
    x_len = x.shape.as_list()[1]
    y_len = y.shape.as_list()[1]
    phi_I = tf.einsum('im,in->imn', x, y)  # 1 5 7
    phi_I = tf.reshape(phi_I, [-1, x_len * y_len])
    phi_I = tf.divide(phi_I,784.0) # 用于规范化 在 784 维上求和 将该求和归一化，以防止值取巨大的值。
    y_ssqrt = tf.multiply(tf.sign(phi_I), tf.sqrt(tf.abs(phi_I) + 1e-12))
    z_l2 = tf.nn.l2_normalize(y_ssqrt, dim=1)  # batchsize*mn
    return tf.squeeze(z_l2,[2])

def bilenear_pooling(x, y):
    x_len = x.shape.as_list()[1]
    y_len = y.shape.as_list()[1]
    phi_I = tf.einsum('im,in->imn', x, y)  # 计算内积矩阵
    phi_I = tf.reshape(phi_I, [-1, x_len * y_len])
    y_ssqrt = tf.multiply(tf.sign(phi_I), tf.sqrt(tf.abs(phi_I) + 1e-12))
    z_l2 = tf.nn.l2_normalize(y_ssqrt, axis=1)  # 对 y_ssqrt 进行 L2 归一化
    return tf.squeeze(z_l2, axis=2)

def mlp(x, hidden_units, dropout_rate):
    for units in hidden_units:
        x = layers.Dense(units, activation=tf.nn.gelu)(x)
        x = layers.Dropout(dropout_rate)(x)
    return x

def masked_categorical_cross_entropy(y_true, y_pred):
    #为不同的损失改权重
    # weights=np.zeros(len(y_true))
    # for i in y_true:
    #     id_true=np.where(y_true==1)
    #     id_pred=np.where(y_pred==np.max(y_pred))
    #     id_distance=np.absolute(id_pred-id_true)
    #     if id_distance>8:
    #         weights[i]=(16-id_distance)/8
    #     else:
    #         weights[i]=id_distance/8
    ##
    cce = keras.losses.CategoricalCrossentropy(from_logits=True)#首先使用softmax将输入转换成概率分布
    #return cce(y_true, y_pred, sample_weight=weights)
    return cce(y_true, y_pred, sample_weight=tf.math.reduce_sum(y_true, axis=-1)) #* weights

class ResnetBlock(keras.Model):
 
    def __init__(self, filters, strides=1, residual_path=False):
        super(ResnetBlock, self).__init__()
        self.filters = filters
        self.strides = strides
        self.residual_path = residual_path
 
        self.c1 = tf.keras.layers.Conv2D(filters, (3, 3), strides=strides, padding='same', use_bias=False)
        self.b1 = tf.keras.layers.BatchNormalization()
        self.a1 = tf.keras.layers.Activation('relu')
 
        self.c2 = tf.keras.layers.Conv2D(filters, (3, 3), strides=1, padding='same', use_bias=False)
        self.b2 = tf.keras.layers.BatchNormalization()
 
        # residual_path为True时，对输入进行下采样，即用1x1的卷积核做卷积操作，保证x能和F(x)维度相同，顺利相加
        if residual_path:
            self.down_c1 = tf.keras.layers.Conv2D(filters, (1, 1), strides=strides, padding='same', use_bias=False)
            self.down_b1 = tf.keras.layers.BatchNormalization()
        
        self.a2 = tf.keras.layers.Activation('relu')
 
    def call(self, inputs):
        residual = inputs  # residual等于输入值本身，即residual=x
        # 将输入通过卷积、BN层、激活层，计算F(x)
        x = self.c1(inputs)
        x = self.b1(x)
        x = self.a1(x)
 
        x = self.c2(x)
        y = self.b2(x)
 
        if self.residual_path:
            residual = self.down_c1(inputs)
            residual = self.down_b1(residual)
 
        out = self.a2(y + residual)  # 最后输出的是两部分的和，即F(x)+x或F(x)+Wx,再过激活函数
        return out
 
 
class ResNet18(keras.Model):
 
    def __init__(self, block_list, initial_filters=64):  # block_list表示每个block有几个卷积层
        super(ResNet18, self).__init__()
        self.num_blocks = len(block_list)  # 共有几个block
        self.block_list = block_list
        self.out_filters = initial_filters
        self.c1 = Conv2D(self.out_filters, (3, 3), strides=1, padding='same', use_bias=False)
        self.b1 = BatchNormalization()
        self.a1 = Activation('relu')
        self.blocks = keras.models.Sequential()
        # 构建ResNet网络结构
        for block_id in range(len(block_list)):  # 第几个resnet block
            for layer_id in range(block_list[block_id]):  # 第几个卷积层
 
                if block_id != 0 and layer_id == 0:  # 对除第一个block以外的block的输入采样
                    block = ResnetBlock(self.out_filters, strides=2, residual_path=True)
                else:
                    block = ResnetBlock(self.out_filters, residual_path=False)
                self.blocks.add(block)  # 将构建好的block加入resnet
            self.out_filters *= 2  # 下一个block的卷积核数是上一个block的2倍
        self.p1 = GlobalAveragePooling2D()
        self.f1 = Dense(64, kernel_regularizer=tf.keras.regularizers.l2())
 
    def call(self, inputs):
        x = self.c1(inputs)
        x = self.b1(x)
        x = self.a1(x)
        x = self.blocks(x)
        x = self.p1(x)
        y = self.f1(x)
        return y

#门控融合的模块
class GatedFusion(keras.Model):   
    def __init__(self, dim=512, output_dim=128, x_gate=True):  
        super(GatedFusion, self).__init__()  
        self.fc_x = Dense(dim, activation=None)  
        self.fc_y = Dense(dim, activation=None)  
        self.fc_out = Dense(output_dim, activation=None)  
        self.x_gate = x_gate  # whether to choose the x to obtain the gate  
        self.sigmoid = keras.activations.sigmoid  
  
    def call(self, inputs, training=False):  
        x, y = inputs  
        out_x = self.fc_x(x)  
        out_y = self.fc_y(y)  
        if self.x_gate:  
            gate = self.sigmoid(out_x)  
            output = self.fc_out(tf.multiply(gate, out_y))  
        else:  
            gate = self.sigmoid(out_y)  
            output = self.fc_out(tf.multiply(out_x, gate))  
        return output

class PatchEncoder(layers.Layer):
    def __init__(self, num_patches, projection_dim):
        super(PatchEncoder, self).__init__()
        self.num_patches = num_patches
        self.projection = layers.Dense(units=projection_dim)
        self.position_embedding = layers.Dense(units=projection_dim)

    def call(self, patch, position):
        encoded = self.projection(patch) + self.position_embedding(position)
        return encoded

def create_transformer_classifier(class_num, input_shape, input_position_shape,input_image_shape, num_patches, projection_dim, num_heads, transformer_units, transformer_layers, mlp_head_units):
    inputs = layers.Input(shape=input_shape)
    inputs_positions = layers.Input(shape=input_position_shape)
    inputs_images=layers.Input(shape=input_image_shape)
    encoded_patches = PatchEncoder(num_patches, projection_dim)(inputs, inputs_positions)

    for _ in range(transformer_layers):
        # Layer normalization 1.
        x1 = layers.LayerNormalization(epsilon=1e-6)(encoded_patches)
        # Create a multi-head attention layer.
        attention_output = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=projection_dim, dropout=0.1
        )(x1, x1)
        # Skip connection 1.
        x2 = layers.Add()([attention_output, encoded_patches])
        # Layer normalization 2.
        x3 = layers.LayerNormalization(epsilon=1e-6)(x2)
        # MLP.
        x3 = mlp(x3, hidden_units=transformer_units, dropout_rate=0.1)
        # Skip connection 2.
        encoded_patches = layers.Add()([x3, x2])

    # Create a [batch_size, projection_dim] tensor.
    representation = layers.LayerNormalization(epsilon=1e-6)(encoded_patches)
    # Add MLP.
    features = mlp(representation[:, 0, :], hidden_units=mlp_head_units, dropout_rate=0.5)
    ###############在这里拼接上图像的特征
    #先用模型卷积出来
    img_features=ResNet50Model([64,64,1])(inputs_images)
    #img_features=ResNet18([2, 2, 2, 2])(inputs_images)
    print('图像特征的维度',img_features.shape)
    #多模态融合之拼接
    #features=bilenear_pooling(features,img_features)
    features=tf.concat([features,img_features],axis=-1)
    #features=ResNet18([2, 2, 2, 2])(inputs_images)

    #多模态融合之门控融合
    # features=GatedFusion()([features,img_features])

    # Classify outputs.
    pos = layers.Dense(class_num, name='pos_out')(features)
    binary = layers.Dense(1, activation='sigmoid', name='cat_out')(features)

    model = keras.Model(inputs=[inputs, inputs_positions,inputs_images], outputs=[pos, binary])

    return model

def run_experiment(ver,startx, starty, patchsize, model, 
                   x_train, x_train_pos,x_train_img,    #训练集的x数据
                   x_train_, x_train_pos_,x_train_img_, #训练集和验证集合起来的x数据
                   y_train, y_train_, y_binary_train,   #训练集的y数据
                   x_test, x_test_pos,x_test_img,       #测试集的x数据
                   x_validation, x_validation_pos,x_validation_img,#验证集的x数据
                   y_validation, y_binary_validation,              #验证集的y数据
                   learning_rate, weight_decay, batch_size, num_epochs):
    optimizer = tfa.optimizers.AdamW(learning_rate=learning_rate, weight_decay=weight_decay)
    model.compile(
        optimizer=optimizer,
        loss={
            'pos_out': masked_categorical_cross_entropy,
            'cat_out': keras.losses.BinaryCrossentropy(from_logits=False),
        },
        metrics={
            'pos_out': keras.metrics.CategoricalAccuracy(name="accuracy"),
            'cat_out':keras.metrics.BinaryAccuracy()
        },
    )

    checkpoint_filepath = os.path.join('./ckpt', 'model_' + startx + '_' + starty + '_' + patchsize+ver, 'ckpt')
    if not os.path.exists(checkpoint_filepath):
        os.makedirs(checkpoint_filepath)
    if len(x_validation[np.where(y_binary_validation == 1)]) < 100:
        checkpoint_callback = keras.callbacks.ModelCheckpoint(
            checkpoint_filepath,
            monitor="pos_out_accuracy",
            save_best_only=True,
            save_weights_only=True,
        )
    else:
        checkpoint_callback = keras.callbacks.ModelCheckpoint(
            checkpoint_filepath,
            monitor="val_pos_out_accuracy",
            save_best_only=True,
            save_weights_only=True,
        )

    #print(x_train)
    #print(x_train_pos)
    #print(y_train)
    #print(y_binary_train)
    print("len(x_validation[np.where(y_binary_validation == 1)])",len(x_validation[np.where(y_binary_validation == 1)]))
    tb=TensorBoard(f'./{ver}logs')
    es=EarlyStopping(monitor='val_pos_out_accuracy', patience=20, verbose=0)
    reduce_lr = ReduceLROnPlateau(monitor='val_pos_out_accuracy', patience=5, mode='auto',verbose=1)
    model.fit(
        x=[x_train, x_train_pos,x_train_img],
        y=[y_train, y_binary_train],
        batch_size=batch_size,
        epochs=num_epochs,
        validation_split=0.0,
        validation_data=([x_validation[np.where(y_binary_validation == 1)], x_validation_pos[np.where(y_binary_validation == 1)],x_validation_img[np.where(y_binary_validation == 1)]], [y_validation[np.where(y_binary_validation == 1)], y_binary_validation[np.where(y_binary_validation == 1)]]),
        callbacks=[checkpoint_callback,tb],
        verbose=2
    )

    print('Inference on all the spots...')
    model.load_weights(checkpoint_filepath)
    pred_centers_test_all = []
    pred_binary_test_all = []
    for i in range(int(len(x_test) / 10000) + 1):
        pred_centers_test_, pred_binary_test_ = model.predict(x = [x_test[i*10000: (i+1)*10000], x_test_pos[i*10000: (i+1)*10000],x_test_img[i*10000: (i+1)*10000]], batch_size=batch_size)
        pred_centers_test_all.append(pred_centers_test_)
        pred_binary_test_all.append(pred_binary_test_)
        gc.collect()
    pred_centers_test = np.vstack(pred_centers_test_all)
    pred_binary_test = np.vstack(pred_binary_test_all)
    #for i in range(len(x_test_pos)):
    #    print(x_test_pos[i][0], pred_binary_test[i], pred_centers_test[i])

    pred_centers_train_all = []
    pred_binary_train_all = []
    for i in range(int(len(x_train_) / 10000) + 1):
        pred_centers_train_, pred_binary_train_ = model.predict(x = [x_train_[i*10000: (i+1)*10000], x_train_pos_[i*10000: (i+1)*10000],x_train_img_[i*10000: (i+1)*10000]], batch_size=batch_size)
        pred_centers_train_all.append(pred_centers_train_)
        pred_binary_train_all.append(pred_binary_train_)
        gc.collect()
    pred_centers_train = np.vstack(pred_centers_train_all)
    pred_binary_train = np.vstack(pred_binary_train_all)
    #for i in range(len(y_train_)):
    #    print(y_train_[i], pred_binary_train[i], pred_centers_train[i])
    x_train_pos__ = np.load('data/x_train_pos{}_'.format(ver) + startx + ':' + starty + ':' + patchsize + ':' + patchsize + '.npz')
    x_train_pos__ = x_train_pos__['x_train_pos']
    x_test_pos_ = np.load('data/x_test_pos{}_'.format(ver) + startx + ':' + starty + ':' + patchsize + ':' + patchsize + '.npz')
    x_test_pos_ = x_test_pos_['x_test_pos']
    #print(y_train_.shape, x_train_pos__.shape)

    print('Write prediction results...')
    with open('results/spot_prediction{}_'.format(ver) + startx + ':' + starty + ':' + patchsize + ':' + patchsize + '.txt', 'w') as fw:
        for i in range(len(y_train_)):
            fw.write(str(x_train_pos__[i][0][0]) + '\t' + str(x_train_pos__[i][0][1]) + '\t' + str(pred_binary_train[i][0]) + '\t' + ':'.join([str(c) for c in pred_centers_train[i]]) + '\n')
        for i in range(len(x_test_pos_)):
            fw.write(str(x_test_pos_[i][0][0]) + '\t' + str(x_test_pos_[i][0][1]) + '\t' + str(pred_binary_test[i][0]) + '\t' + ':'.join([str(c) for c in pred_centers_test[i]]) + '\n')

    return

def train(ver,startx, starty, patchsize, epochs, val_ratio):
    startx = str(startx)
    starty = str(starty)
    patchsize = str(patchsize)
    try:
        os.mkdir('results/')
    except FileExistsError:
        print('results folder exists.')
    ##加载数据
    x_train_ = np.load('data/x_train{}_'.format(ver) + startx + ':' + starty + ':' + patchsize + ':' + patchsize + '.npz')
    x_train_ = x_train_['x_train'].astype(np.float32)
    x_train_pos_ = np.load('data/x_train_pos{}_'.format(ver) + startx + ':' + starty + ':' + patchsize + ':' + patchsize + '.npz')
    x_train_pos_ = x_train_pos_['x_train_pos'].astype(np.int32)
    x_train_img_ = np.load('data/x_train_img{}_'.format(ver) + startx + ':' + starty + ':' + patchsize + ':' + patchsize + '.npz')
    x_train_img_ = x_train_img_['x_train_img'].astype(np.int32)   
    y_train_ = np.load('data/y_train{}_'.format(ver) + startx + ':' + starty + ':' + patchsize + ':' + patchsize + '.npz')
    y_train_ = y_train_['y_train']
    y_binary_train_ = np.load('data/y_binary_train{}_'.format(ver) + startx + ':' + starty + ':' + patchsize + ':' + patchsize + '.npz')
    y_binary_train_ = y_binary_train_['y_binary_train'].astype(np.int32)
    x_test = np.load('data/x_test{}_'.format(ver) + startx + ':' + starty + ':' + patchsize + ':' + patchsize + '.npz')
    x_test = x_test['x_test'].astype(np.float32)
    x_test_pos = np.load('data/x_test_pos{}_'.format(ver) + startx + ':' + starty + ':' + patchsize + ':' + patchsize + '.npz')
    x_test_pos = x_test_pos['x_test_pos'].astype(np.int32)
    x_test_img = np.load('data/x_test_img{}_'.format(ver) + startx + ':' + starty + ':' + patchsize + ':' + patchsize + '.npz')
    x_test_img = x_test_img['x_test_img'].astype(np.int32)    
    class_num = 16

    x_train_select = []
    x_validation_select = []
    adata = ad.read_h5ad('data/spots{}'.format(ver) + startx + ':' + starty + ':' + patchsize + ':' + patchsize + '.h5ad')
    #划分训练集和验证集的标签，选择了一块特定区域内的采样点为验证集
    for i in range(len(x_train_pos_)):
        if x_train_pos_[i][0][0] > int(adata.X.shape[0] * (1 - np.sqrt(val_ratio))) and x_train_pos_[i][0][1] > int(adata.X.shape[1] * (1 - np.sqrt(val_ratio))):
            x_validation_select.append(i)
        else:
            x_train_select.append(i)
    #根据正样本点的坐标x_train_pos_[i][0]及其所属的细胞核中心的坐标y_train_[i]计算方向标签d(一个16维的数组)
    for i in range(len(y_train_)):
        #如果是正样本点
        if y_train_[i][0] != -1:
            y_train_[i] = y_train_[i] - x_train_pos_[i][0]
        else:
            y_train_[i][0] = -9999
            y_train_[i][1] = -9999
    y_train_ = dir_to_class(y_train_, class_num)

    #好像是将采样点的绝对坐标转成了相对新采样点的相对坐标
    for i in range(len(x_train_pos_)):
        for j in range(1, len(x_train_pos_[i])):
            x_train_pos_[i][j] = x_train_pos_[i][j] - x_train_pos_[i][0]
        x_train_pos_[i][0] = x_train_pos_[i][0] - x_train_pos_[i][0]
    for i in range(len(x_test_pos)):
        for j in range(1, len(x_test_pos[i])):
            x_test_pos[i][j] = x_test_pos[i][j] - x_test_pos[i][0]
        x_test_pos[i][0] = x_test_pos[i][0] - x_test_pos[i][0]

    #根据标签产生对应的训练和验证数据集
    x_train = x_train_[x_train_select]
    x_train_pos = x_train_pos_[x_train_select]
    x_train_img=x_train_img_[x_train_select]
    y_train = y_train_[x_train_select]
    y_binary_train = y_binary_train_[x_train_select]
    x_validation = x_train_[x_validation_select]
    x_validation_pos = x_train_pos_[x_validation_select]
    x_validation_img = x_train_img_[x_validation_select]
    y_validation = y_train_[x_validation_select]
    y_binary_validation = y_binary_train_[x_validation_select]

    #为模型输入列一些参数
    input_shape = (x_train.shape[1], x_train.shape[2])
    input_position_shape = (x_train_pos.shape[1], x_train_pos.shape[2])
    input_image_shape = (x_train_img.shape[1], x_train_img.shape[2],x_train_img.shape[3])
    print("input_shape input_position_shape input_image_shape:{} 、{}、{}".format(input_shape,input_position_shape,input_image_shape))

    learning_rate = 0.001
    weight_decay = 0.0001
    batch_size = 10
    num_epochs = epochs
    num_patches = x_train.shape[1]
    projection_dim = 512
    num_heads = 1
    transformer_units = [
        projection_dim * 2,
        projection_dim,
    ]  # Size of the transformer layers
    transformer_layers = 8
    mlp_head_units = [1024, 256]  # Size of the dense layers of the final classifier

    transformer_classifier = create_transformer_classifier(class_num, input_shape, input_position_shape,input_image_shape, num_patches, projection_dim, num_heads, transformer_units, transformer_layers, mlp_head_units)
    run_experiment(ver,startx, starty, patchsize, transformer_classifier, x_train, x_train_pos,x_train_img, x_train_, x_train_pos_,x_train_img_, y_train, y_train_, y_binary_train, x_test, x_test_pos,x_test_img, x_validation, x_validation_pos,x_validation_img, y_validation, y_binary_validation, learning_rate, weight_decay, batch_size, num_epochs)
