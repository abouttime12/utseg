import numpy as np
import tensorflow as tf
import keras
#from tensorflow.python import keras
#from tensorflow.python.keras import layers
from keras import layers 
from keras import backend
from keras.layers import LayerNormalization
from keras.callbacks import EarlyStopping
from sklearn.model_selection import KFold
#from tensorflow.python.keras.layers import LayerNormalization
import tensorflow_addons as tfa
import gc
# from tensorflow.keras.layers.experimental import preprocessing
#from keras.layers.experimental import preprocessing
import os
import anndata as ad
from tensorflow.python.ops.numpy_ops import np_config
np_config.enable_numpy_behavior()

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

def mlp(x, hidden_units, dropout_rate):
    for units in hidden_units:
        x = layers.Dense(units, activation=tf.nn.gelu)(x)
        x = layers.Dropout(dropout_rate)(x)
    return x

def masked_categorical_cross_entropy(y_true, y_pred):
    cce = keras.losses.CategoricalCrossentropy(from_logits=True)#首先使用softmax将输入转换成概率分布
    return cce(y_true, y_pred, sample_weight=tf.math.reduce_sum(y_true, axis=-1)) #* weights

#这里原本是融合x和s，加上了图像的
class PatchEncoder(layers.Layer):
    def __init__(self, num_patches, projection_dim):
        super(PatchEncoder, self).__init__()
        self.num_patches = num_patches
        self.projection = layers.Dense(units=projection_dim/2)
        self.position_embedding = layers.Dense(units=projection_dim)
        #加入一个图像embedding
        self.image_embedding = layers.Dense(units=projection_dim/2)

        #加入可训练权重
        #self.projection_weight = self.add_weight(shape=(), initializer=tf.constant_initializer(0.5), trainable=True,name='w1')
        #self.position_weight = self.add_weight(shape=(), initializer=tf.constant_initializer(0.3), trainable=True,name='w2')
        #self.image_weight = 1-self.projection_weight

    def call(self, patch, position,image):
        #encoded = self.projection(patch) + self.position_embedding(position)+self.image_embedding(image)
        concat_with_img=tf.concat([self.projection(patch),self.image_embedding(image)],axis=-1)
        encoded = concat_with_img + self.position_embedding(position)
        #encoded = self.projection(patch)*self.projection_weight + self.position_embedding(position)+self.image_embedding(image)*self.image_weight
        return encoded

#SE模块
def SE_Block(input_tensor,ratio = 16):
    input_shape = tf.keras.backend.int_shape(input_tensor)
    squeeze = tf.keras.layers.GlobalAveragePooling1D()(input_tensor)
    excitation = tf.keras.layers.Dense(units = input_shape[-1]//ratio, kernel_initializer='he_normal',activation='relu')(squeeze)
    excitation = tf.keras.layers.Dense(units = input_shape[-1],activation='sigmoid')(excitation)
    #excitation = tf.reshape(excitation, [-1, 1, input_shape[-1]])
    scale = tf.keras.layers.Multiply()([input_tensor, excitation])
    return scale



def create_transformer_classifier(class_num, input_shape, input_position_shape,input_image_shape, num_patches, projection_dim, num_heads, transformer_units, transformer_layers, mlp_head_units):

    inputs = layers.Input(shape=input_shape)
    inputs_positions = layers.Input(shape=input_position_shape)
    inputs_images=layers.Input(shape=input_image_shape)
    encoded_patches = PatchEncoder(num_patches, projection_dim)(inputs, inputs_positions,inputs_images)
    #添加SE模块
    encoded_patches=SE_Block(encoded_patches)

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
    # Classify outputs.
    pos = layers.Dense(class_num, name='pos_out')(features)
    binary = layers.Dense(1, activation='sigmoid', name='cat_out')(features)

    model = keras.Model(inputs=[inputs, inputs_positions,inputs_images], outputs=[pos, binary])
    return model

def run_experiment(ver,startx, starty, patchsize, model, 
                   x_train, x_train_pos,x_train_img,    #训练集的x数据
                   x_train_, x_train_pos_,x_train_img_, #训练集和验证集合起来的的x数据
                   y_train_, y_binary_train_,#训练集和验证集合起来的的y数据
                   y_train, y_train_, y_binary_train,   #训练集的y数据
                   x_test, x_test_pos,x_test_img,       #测试集的x数据
                   x_validation, x_validation_pos,x_validation_img,#验证集的x数据
                   y_validation, y_binary_validation,              #验证集的y数据
                   learning_rate, weight_decay, batch_size, num_epochs,
                   class_num, projection_dim, num_heads, transformer_units, transformer_layers, mlp_head_units):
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


    #print("len(x_validation[np.where(y_binary_validation == 1)])",len(x_validation[np.where(y_binary_validation == 1)]))

    
    input_shape = (x_train.shape[1], x_train.shape[2])
    input_position_shape = (x_train_pos.shape[1], x_train_pos.shape[2])
    input_image_shape = (x_train_img.shape[1], x_train_img.shape[2])
    print("input_shape input_position_shape input_image_shape:{} 、{}、{}".format(input_shape,input_position_shape,input_image_shape))
    num_patches = x_train.shape[1]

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
    checkpoint_callback = keras.callbacks.ModelCheckpoint(
        checkpoint_filepath,
        monitor="val_pos_out_accuracy",
        save_best_only=True,
        save_weights_only=True,
    )     
    #早停机制
    es=EarlyStopping(monitor='val_pos_out_accuracy', patience=5, verbose=0)

    model.fit(
        x=[x_train, x_train_pos,x_train_img],
        y=[y_train, y_binary_train],
        batch_size=batch_size,
        epochs=num_epochs,
        validation_split=0.0,
        validation_data=([x_validation, x_validation_pos,x_validation_img], [y_validation, y_binary_validation]),
        callbacks=[checkpoint_callback,es],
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
    input_image_shape = (x_train_img.shape[1], x_train_img.shape[2])
    print("input_shape input_position_shape input_image_shape:{} 、{}、{}".format(input_shape,input_position_shape,input_image_shape))

    learning_rate=0.001
    weight_decay=0.0001
    batch_size=10
    num_epochs=epochs
    #num_patches = x_train.shape[1]
    projection_dim=64
    num_heads=1
    transformer_units=[projection_dim * 2,projection_dim,]  # Size of the transformer layers
    transformer_layers=8
    mlp_head_units=[1024, 256]  # Size of the dense layers of the final classifier

    transformer_classifier = create_transformer_classifier(class_num, input_shape, input_position_shape,input_image_shape, num_patches, projection_dim, num_heads, transformer_units, transformer_layers, mlp_head_units)
    run_experiment(ver,startx, starty, patchsize, transformer_classifier, x_train, x_train_pos,x_train_img, x_train_, x_train_pos_,x_train_img_, y_train, y_train_, y_binary_train, x_test, x_test_pos,x_test_img, x_validation, x_validation_pos,x_validation_img, y_validation, y_binary_validation, learning_rate, weight_decay, batch_size, num_epochs)

