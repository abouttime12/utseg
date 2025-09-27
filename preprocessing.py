import spateo as st
import scanpy as sc
import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics.pairwise import euclidean_distances
import pandas as pd
import math
import os
from scipy.sparse import lil_matrix, csr_matrix, vstack
import cv2
from PIL import Image
#######################################定义一个寻找稀疏矩阵中全零行的函数
def find_zero_rows(all_exp_merged_bins):
    zero_rows = []
    print('find_zero_rows',all_exp_merged_bins.shape[0])
    for i in range(all_exp_merged_bins.shape[0]):
        if np.sum(all_exp_merged_bins[i, :]) == 0:
            zero_rows.append(i)
    return zero_rows
#######################################定义一个对没有任何rna采样点平滑的函数，使其值为外圈一层采样点的平均值
def smooth_spot(zero_rows,matrix_change,all_exp_merged_bins):
    all_exp_merged_bins_nochange= all_exp_merged_bins.copy()
    for i in zero_rows:
        row_indices,col_indices=np.where(matrix_change == i)
        row_indices=int(row_indices)
        col_indices=int(col_indices)
        neighbors_number = []
        for k in [-2,-1, 0, 1,2]:
            for n in [-2,-1, 0, 1,2]:
                if row_indices + k >= 0 and row_indices + k <matrix_change.shape[0] and col_indices+ n >= 0 and col_indices + n <matrix_change.shape[1]:
                    neighbors_number.append(int(matrix_change[row_indices + k, col_indices + n]))
        neighbors=all_exp_merged_bins_nochange[neighbors_number]
        all_exp_merged_bins[i]=np.mean(neighbors,axis=0)
    return all_exp_merged_bins
#######################################定义一个从左上角采样点开始切割图像的函数,切割图像保存在指定文件夹并返回图像的覆盖率
def cut_image(i,j,stain_image,pos_sample,w,h,name_imgdir):
    img_patch_lefttopx,img_patch_lefttopy=min(i[0] for i in pos_sample),min(i[1] for i in pos_sample)
    #查看切割的图像能覆盖多少点
    count_inimg=sum(1 for i in pos_sample if img_patch_lefttopx<=i[0]<=img_patch_lefttopx+w and img_patch_lefttopy<=i[1]<=img_patch_lefttopy+h)
    percentage_inimg=count_inimg/len(pos_sample)
    if percentage_inimg<0.5:
        img_patch_rightlowx,img_patch_rightlowy=max(i[0] for i in pos_sample),max(i[1] for i in pos_sample)
        count_inimg_new=sum(1 for i in pos_sample if img_patch_rightlowx-w<=i[0]<=img_patch_rightlowx and img_patch_rightlowy-h<=i[1]<=img_patch_rightlowy)
        if count_inimg_new/len(pos_sample)>percentage_inimg:  
            percentage_inimg=count_inimg_new/len(pos_sample)
            img_patch_lefttopx,img_patch_lefttopy=img_patch_rightlowx-w,img_patch_rightlowy-h
    #切割图象
    stain_image_patch=Image.fromarray(stain_image)
    stain_image_patch=stain_image_patch.crop((img_patch_lefttopx,img_patch_lefttopy,img_patch_lefttopx+w,img_patch_lefttopy+h))
    stain_image_patch.save('{}/imgpatch{}:{}.png'.format(name_imgdir,i,j))
    return percentage_inimg
#######################################定义一个从采样点中心确定切割图像左上角坐标的函数,切割图像保存在指定文件夹并返回图像的覆盖率
def cut_image2(i,j,stain_image,pos_sample,n,downrs,name_imgdir):
    img_patch_lefttopx,img_patch_lefttopy=i-downrs*n,j-downrs*n
    count_inimg=sum(1 for i in pos_sample if img_patch_lefttopx<=i[0]<=img_patch_lefttopx+2*n*downrs and img_patch_lefttopy<=i[1]<=img_patch_lefttopy+2*n*downrs)
    percentage_inimg=count_inimg/len(pos_sample)
    stain_image_patch=Image.fromarray(stain_image)
    stain_image_patch=stain_image_patch.crop((img_patch_lefttopx,img_patch_lefttopy,img_patch_lefttopx+2*n*downrs,img_patch_lefttopy+2*n*downrs))
    stain_image_patch.save('{}/imgpatch{}:{}.png'.format(name_imgdir,i,j))
    return percentage_inimg    
#######################################定义一个统计图像覆盖率比例的函数
def rate(list_percentage_inimg):
    sameas100=round((list_percentage_inimg.count(1.0)/len(list_percentage_inimg))*100,2)
    morethan90=round((sum(1 for i in list_percentage_inimg if i>=0.9)/len(list_percentage_inimg))*100,2)
    morethan80=round((sum(1 for i in list_percentage_inimg if i>=0.8)/len(list_percentage_inimg))*100,2)
    lessthan50=round((sum(1 for i in list_percentage_inimg if i<=0.5)/len(list_percentage_inimg))*100,2)
    print('覆盖率100%的占比为{}%,覆盖率大于90%的占比为{}%,覆盖率大于80%的占比为{}%,覆盖率小于50%的占比为{}%.'.format(sameas100,morethan90,morethan80,lessthan50))
#######################################定义一个围绕采样点切割9*9的图像并展平为一维向量的函数
def crop_and_flatten(image_array, pos_sample):
    i,j=pos_sample[0],pos_sample[1]
    patch = image_array[i+100-32:i+100+32, j+100-32:j+100+32]
    #patch_flat = patch.flatten()
    return patch
def symmetric_padding(image, x, y, pad):
    h, w, _ = image.shape
    x_start = max(x - pad, 0)
    x_end = min(x + pad + 1, w)
    y_start = max(y - pad, 0)
    y_end = min(y + pad + 1, h)
    patch = image[y_start:y_end, x_start:x_end]

    pad_left = max(pad - x, 0)
    pad_right = max(pad - (w - x - 1), 0)
    pad_top = max(pad - y, 0)
    pad_bottom = max(pad - (h - y - 1), 0)

    padded_patch = cv2.copyMakeBorder(patch, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_REFLECT)

    return padded_patch    
def preprocess(ver,bin_file, image_file, prealigned, align, startx, starty, patchsize, bin_size, n_neighbor):
    #read data
    if prealigned:
        adatasub = st.io.read_bgi_agg(bin_file, image_file, prealigned=True)
    else:
        adatasub = st.io.read_bgi_agg(bin_file, image_file)
    if int(patchsize) > 0:
        adatasub = adatasub[int(startx):int(startx)+int(patchsize),int(starty):int(starty)+int(patchsize)]

    startx = str(startx)
    starty = str(starty)
    patchsize = str(patchsize)

    print('adatasub.shape',adatasub.shape)
    adatasub.layers['unspliced'] = adatasub.X
    patchsizex = adatasub.X.shape[0]
    patchsizey = adatasub.X.shape[1]

    
    #align staining image with bins
    before = adatasub.layers['stain'].copy()
    # if align:
    #     st.cs.refine_alignment(adatasub, mode=align, transform_layers=['stain'])

    fig, axes = plt.subplots(ncols=2, figsize=(16, 8), tight_layout=True)
    axes[0].imshow(before)
    st.pl.imshow(adatasub, 'unspliced', ax=axes[0], alpha=0.6, cmap='Reds', vmax=10, use_scale=False, save_show_or_return='return')
    axes[0].set_title('before alignment')
    st.pl.imshow(adatasub, 'stain', ax=axes[1], use_scale=False, save_show_or_return='return')
    st.pl.imshow(adatasub, 'unspliced', ax=axes[1], alpha=0.6, cmap='Reds', vmax=10, use_scale=False, save_show_or_return='return')
    axes[1].set_title('after alignment')

    try:
        os.mkdir('fig/')
    except FileExistsError:
        print('fig folder exists')

    plt.savefig('fig/alignment{}'.format(ver) + startx + ':' + starty + ':' + patchsize + ':' + patchsize + '.png')

    #nucleus segmentation from staining image
    fig, ax = plt.subplots(figsize=(8, 8), tight_layout=True)


    st.cs.mask_nuclei_from_stain(adatasub, otsu_classes = 4, otsu_index=1)
    st.pl.imshow(adatasub, 'stain_mask', ax = ax)

    plt.savefig('fig/stain_mask{}'.format(ver) + startx + ':' + starty + ':' + patchsize + ':' + patchsize + '.png')

    st.cs.find_peaks_from_mask(adatasub, 'stain', 7)
    st.cs.watershed(adatasub, 'stain', 5, out_layer='watershed_labels')#watershed_labels代表该像素点属于这个编号的细胞核
                   #输入  待分割的原始数据层 用于高斯模糊的内核大小 保存结果的层

    fig, ax = plt.subplots(figsize=(8, 8), tight_layout=True)
    st.pl.imshow(adatasub, 'stain', save_show_or_return='return', ax=ax)
    st.pl.imshow(adatasub, 'watershed_labels', labels=True, alpha=0.5, ax=ax)
    plt.savefig('fig/watershed_labels{}'.format(ver) + startx + ':' + starty + ':' + patchsize + ':' + patchsize + '.png')
    #adatasub.write('data/Mouse_brain_Adult_5800:8000:900:900.h5ad')
    #print(adatasub)

    adatasub.write('data/spots{}'.format(ver) + startx + ':' + starty + ':' + patchsize + ':' + patchsize + '.h5ad')

    print('Prepare data for neural network...')
    #print(adatasub.layers['watershed_labels'])
    #print(np.max(set(adatasub.layers['watershed_labels'].reshape((1, -1))[0])))
    #print(adatasub.uns['spatial'])

    watershed2x = {}#{细胞核编号：[位于此细胞核内的点的横坐标]}
    watershed2y = {}#{细胞核编号：[位于此细胞核内的点的纵坐标]}
    #加一段将分水岭分割细胞核的结果记录下来的
    fw = open('results/spot2nucl{}_'.format(ver) + startx + ':' + starty + ':' + patchsize + ':' + patchsize + '.txt', 'w')
    for i in range(adatasub.layers['watershed_labels'].shape[0]):
        for j in range(adatasub.layers['watershed_labels'].shape[1]):
            if adatasub.layers['watershed_labels'][i, j] == 0:
                continue
            if adatasub.layers['watershed_labels'][i, j] in watershed2x:
                watershed2x[adatasub.layers['watershed_labels'][i, j]].append(i)
                watershed2y[adatasub.layers['watershed_labels'][i, j]].append(j)
            else:
                watershed2x[adatasub.layers['watershed_labels'][i, j]] = [i]
                watershed2y[adatasub.layers['watershed_labels'][i, j]] = [j]
            fw.write(str(i) + ':' + str(j) + '\t' + str(adatasub.layers['watershed_labels'][i, j]) + '\n')
    fw.close()

    watershed2center = {}#{细胞核编号：[此细胞核中心的横坐标，此细胞核中心的横坐标]}
    sizes = []#不同细胞核所含像素点的大小
    for nucleus in watershed2x:
        watershed2center[nucleus] = [np.mean(watershed2x[nucleus]), np.mean(watershed2y[nucleus])]
        sizes.append(len(watershed2x[nucleus]))
    #print(np.min(sizes), np.max(sizes), np.mean(sizes))
    print('#nucleus分水岭识别的细胞核个数:', len(watershed2center))#有1115个

    #find xmin ymin  找采样点坐标中所有的横纵坐标及其最小值
    xall = []
    yall = []
    with open(bin_file) as fr:
        header = fr.readline()
        for line in fr:
            gene, x, y, count = line.split()
            xall.append(int(x))
            yall.append(int(y))
    xmin = np.min(xall)
    ymin = np.min(yall)
    print('binfile的横轴坐标最值 ',np.min(xall), np.min(yall), np.max(xall), np.max(yall))

    #find all the genes in the range geneid是一个字典，对基因名称编序号  
    geneid = {}
    genecnt = 0
    id2gene = {}
    with open(bin_file) as fr:
        header = fr.readline()
        for line in fr:
            gene, x, y, count = line.split()
            if gene not in geneid:
                geneid[gene] = genecnt
                id2gene[genecnt] = gene
                genecnt += 1

    idx2exp = {}
    downrs = bin_size
    with open(bin_file) as fr:
        header = fr.readline()
        for line in fr:
            gene, x, y, count = line.split()
            x = int(x) - xmin
            y = int(y) - ymin
            if gene not in geneid:
                continue
            if int(x) < int(startx) or int(x) >= int(startx) + int(patchsizex) or int(y) < int(starty) or int(y) >= int(starty) + int(patchsizey):
                continue
            ########9个坐标号对应一个矩阵行号，先行后列排序，idx是矩阵的行号，相当于3*3个点合并成的大点的序号
            idx = int(math.floor((int(x) - int(startx)) / downrs) * math.ceil(patchsizey / downrs) + math.floor((int(y) - int(starty)) / downrs))
            if idx not in idx2exp:
                idx2exp[idx] = {}
                idx2exp[idx][geneid[gene]] = int(count)
            elif geneid[gene] not in idx2exp[idx]:
                idx2exp[idx][geneid[gene]] = int(count)
            else:
                idx2exp[idx][geneid[gene]] += int(count)

    all_exp_merged_bins = lil_matrix((int(math.ceil(patchsizex / downrs) * math.ceil(patchsizey / downrs)), genecnt), dtype=np.int8)
    for idx in idx2exp:
        for gid in idx2exp[idx]:
            all_exp_merged_bins[idx, gid] = idx2exp[idx][gid]
            #print(idx, gid, idx2exp[idx][gid])
    
    print(all_exp_merged_bins.shape)
    

    #####################################找genecnt都为0的采样点
    # zero_rows=find_zero_rows(all_exp_merged_bins)
    # print('没有检测到任何rna的采样点个数为:',len(zero_rows))
    # ######################################先将矩阵的每一行对应到400*400的坐标系统中
    # matrix_change=np.zeros((int(math.ceil(patchsizex / downrs)),int(math.ceil(patchsizey / downrs))))
    # z=0
    # for i in range(int(math.ceil(patchsizex / downrs))):
    #     for j in range(int(math.ceil(patchsizey / downrs))):
    #         matrix_change[i,j]=z
    #         z+=1  
    # ######################################对采样点平滑处理
    # all_exp_merged_bins=smooth_spot(zero_rows,matrix_change,all_exp_merged_bins)
    # zero_rows2=find_zero_rows(all_exp_merged_bins)
    # print('平滑一轮后没有检测到任何rna的采样点个数为：',len(zero_rows2))
    
    # all_exp_merged_bins=smooth_spot(zero_rows2,matrix_change,all_exp_merged_bins)    
    # zero_rows3=find_zero_rows(all_exp_merged_bins)
    #print('平滑两轮后没有检测到任何rna的采样点个数为：',len(zero_rows3))

    all_exp_merged_bins = all_exp_merged_bins.tocsr()
    all_exp_merged_bins_ad = ad.AnnData(
        all_exp_merged_bins,
        obs=pd.DataFrame(index=[i for i in range(all_exp_merged_bins.shape[0])]),
        var=pd.DataFrame(index=[i for i in range(all_exp_merged_bins.shape[1])]),
    )
    sc.pp.highly_variable_genes(all_exp_merged_bins_ad, n_top_genes=2000, flavor='seurat_v3', span=1.0)
    selected_index = all_exp_merged_bins_ad.var[all_exp_merged_bins_ad.var.highly_variable].index
    selected_index = list(selected_index)
    selected_index = [int(i) for i in selected_index]
    #selected_index = geneidx[selected_index]
    #print(selected_index, len(selected_index))

    with open('data/variable_genes{}'.format(ver) + startx + ':' + starty + ':' + patchsize + ':' + patchsize + '.txt', 'w') as fw:
        for id in selected_index:
            fw.write(id2gene[id] + '\n')

    #check total gene counts
    all_exp_merged_bins = all_exp_merged_bins.toarray()[:, selected_index]
    print('all_exp_merged_bins.shape',all_exp_merged_bins.shape)


    #######################################检测零采样点
    # zero_rows=find_zero_rows(all_exp_merged_bins)
    # print('没有在所选的2000基因上检测到任何rna的采样点个数为:',len(zero_rows))
    # #######################################先将矩阵的每一行对应到合并点的坐标系统中
    # matrix_change=np.zeros((int(math.ceil(patchsizex / downrs)),int(math.ceil(patchsizey / downrs))))
    # z=0
    # for i in range(int(math.ceil(patchsizex / downrs))):
    #     for j in range(int(math.ceil(patchsizey / downrs))):
    #         matrix_change[i,j]=z
    #         z+=1  
    # #######################################对采样点平滑处理
    # all_exp_merged_bins=smooth_spot(zero_rows,matrix_change,all_exp_merged_bins)
    # zero_rows2=find_zero_rows(all_exp_merged_bins)
    # print('平滑一轮后没有在所选的2000基因上检测到任何rna的采样点个数为：',len(zero_rows2))
    # all_exp_merged_bins=smooth_spot(zero_rows2,matrix_change,all_exp_merged_bins)    
    # zero_rows3=find_zero_rows(all_exp_merged_bins)
    # print('平滑两轮后没有在所选的2000基因上检测到任何rna的采样点个数为：',len(zero_rows3))

    cell_bins = {}
    x_train_tmp = []
    x_train = []
    x_train_pos = []
    y_train = []
    y_binary_train = []
    x_train_bg_tmp = []
    x_train_bg = []
    x_train_pos_bg = []
    y_train_bg = []
    y_binary_train_bg = []
    x_test_tmp = []
    x_test= []
    x_test_pos = []
    offsets = []
    ###新加几个
    x_train_pos_maxx=[]
    x_train_pos_minx=[]
    x_train_pos_maxy=[]
    x_train_pos_miny=[]
    x_train_pos_size=[]
    list_count_inimg,list_percentage_inimg=[],[]
    list_percentage_inimg2,list_percentage_inimg3=[],[]
    ###加几个用于储存图像展平后的向量
    x_train_img=[]
    x_train_img_bg=[]
    x_test_img=[]

    w=h=39
    n=6
    try:
        os.mkdir('trainfig/')
    except FileExistsError:
        print('trainfig folder exists')
    try:
        os.mkdir('testfig/')
    except FileExistsError:
        print('testfig folder exists')
    #这一步产生到达邻居点的步长，周围10圈的点，21*21=441
    for dis in range(1, 11):
        for dy in range(-dis, dis + 1):
            offsets.append([-dis * downrs, dy * downrs])
        for dy in range(-dis, dis + 1):
            offsets.append([dis * downrs, dy * downrs])
        for dx in range(-dis + 1, dis):
            offsets.append([dx * downrs, -dis * downrs])
        for dx in range(-dis + 1, dis):
            offsets.append([dx * downrs, dis * downrs])
    #加：读取图片array
    img = Image.open(image_file)
    image_array0 = np.array(img)
    image_array = np.pad(image_array0, pad_width=100, mode='symmetric')

    #开始遍历采样点，共400*400个，跳过零采样点
    for i in range(adatasub.layers['watershed_labels'].shape[0]):
        if (i + 1) % 100 == 0:
            print("finished {0:.0%}".format(i / adatasub.layers['watershed_labels'].shape[0]))
        for j in range(adatasub.layers['watershed_labels'].shape[1]):
            if (not i % downrs == 0) or (not j % downrs == 0):
                continue
            idx = int(math.floor(i / downrs) * math.ceil(patchsizey / downrs) + math.floor(j / downrs))
            #如果是细胞核内的点，即正样本点
            if adatasub.layers['watershed_labels'][i, j] > 0:
                if idx >= 0 and idx < all_exp_merged_bins.shape[0] and np.sum(all_exp_merged_bins[idx, :]) > 0:
                    #这一个是合并后点的基因表达
                    x_train_sample = [all_exp_merged_bins[idx, :]]
                    #使用9个点中最左上角的点的坐标作为合并后采样点的坐标
                    x_train_pos_sample = [[i, j]]
                    #加入9*9图像展成的向量
                    x_train_img_sample=[crop_and_flatten(image_array,[i,j])]
                    # cut_image(i,j,image_file,x_train_pos_sample,32,32,'1111')

                    # stain_image_patch=Image.fromarray(image_file)
                    # stain_image_patch=stain_image_patch.crop((i+50-16,j+50-16,i+50+16,j+50+16))
                    # stain_image_patch.save('testfig/imgpatch{}:{}.png'.format(i,j))
                    #这一个是此点所在细胞核的中心点的横纵坐标
                    y_train_sample = [watershed2center[adatasub.layers['watershed_labels'][i, j]]]
                    for dx, dy in offsets:
                        if len(x_train_sample) == n_neighbor:
                            break
                        x = i + dx
                        y = j + dy
                        if x < 0 or x >= adatasub.layers['watershed_labels'].shape[0] or y < 0 or y >= adatasub.layers['watershed_labels'].shape[1]:
                            continue
                        idx_nb = int(math.floor(x / downrs) * math.ceil(patchsizey / downrs) + math.floor(y / downrs))
                        if idx_nb >= 0 and idx_nb < all_exp_merged_bins.shape[0] and np.sum(all_exp_merged_bins[idx_nb, :]) > 0:
                            x_train_sample.append(all_exp_merged_bins[idx_nb, :])
                            x_train_pos_sample.append([x, y])
                            #加入9*9图像展成的向量
                            #x_train_img_sample.append(crop_and_flatten(image_array,[x,y]))
                    if len(x_train_sample) < n_neighbor:
                        continue
                    #x_train_sample是每个采样点以及临近采样点的基因表达信息
                    #x_train_tmp是所有采样点的基因表达信息
                    x_train_tmp.append(x_train_sample)
                    if len(x_train_tmp) > 500:
                        x_train.extend(x_train_tmp)
                        x_train_tmp = []
                        #print('np.array(x_train).shape',np.array(x_train).shape)
                    #print(x_train)
                    #print('len(x_train_tmp)',len(x_train_tmp))
                    x_train_pos.append(x_train_pos_sample)
                    #加入一个储存图像信息的
                    x_train_img.append(x_train_img_sample)
                    y_train.append(y_train_sample)
                    y_binary_train.append(1)
                    # x_train_pos_maxx.append(np.max(i[0] for i in x_train_pos_sample))
                    # x_train_pos_minx.append(np.min(i[0] for i in x_train_pos_sample))
                    # x_train_pos_maxy.append(np.max(i[1] for i in x_train_pos_sample))
                    # x_train_pos_maxy.append(np.min(i[1] for i in x_train_pos_sample))
                    # x_train_pos_size.append([np.ptp([i[0] for i in x_train_pos_sample]),np.ptp([i[1] for i in x_train_pos_sample])])
                    
                    
                    #方法一切割：以最左上角采样点的坐标为patch的左上角坐标，切割预定尺寸的
                    # stain_image = Image.open(image_file)
                    # stain_image_array = np.array(stain_image)
                    # percentage_inimg=cut_image(i,j,stain_image_array,x_train_pos_sample,32,32,'trainfig')
                    # list_percentage_inimg.append(percentage_inimg)
                    # #方法二切割：切割采样点周围预定圈数的（不考虑边角版）
                    # img_patch_lefttopx,img_patch_lefttopy=i-downrs*n,j-downrs*n
                    # if img_patch_lefttopx < 0 or img_patch_lefttopx+2*n*downrs >= adatasub.layers['watershed_labels'].shape[0] or img_patch_lefttopy < 0 or img_patch_lefttopy+2*n*downrs >= adatasub.layers['watershed_labels'].shape[1]:
                    #     continue
                    # percentage_inimg=cut_image2(i,j,stain_image,x_train_pos_sample,n,downrs,'trainfig')
                    # list_percentage_inimg.append(percentage_inimg)                    


            #如果不是细胞核内的点
            else:
                if idx >= 0 and idx < all_exp_merged_bins.shape[0] and np.sum(all_exp_merged_bins[idx, :]) > 0:
                    backgroud = True
                    #这个循环是用距离和阈值两个条件来限制背景点
                    for nucleus in watershed2center:
                        if (i - watershed2center[nucleus][0]) ** 2 + (j - watershed2center[nucleus][1]) ** 2 <= 900 or adatasub.layers['stain'][i, j] > 10:
                            backgroud = False
                            break
                    #如果是负样本点
                    if backgroud:
                        if len(x_train_bg) + len(x_train_bg_tmp) >= len(x_train) + len(x_train_tmp):
                            continue
                        x_train_sample = [all_exp_merged_bins[idx, :]]
                        x_train_pos_sample = [[i, j]]
                        #加入9*9图像展成的向量
                        x_train_img_sample=[crop_and_flatten(image_array,[i,j])]
                        y_train_sample = [[-1, -1]]
                        for dx, dy in offsets:
                            if len(x_train_sample) == n_neighbor:
                                break
                            x = i + dx
                            y = j + dy
                            if x < 0 or x >= adatasub.layers['watershed_labels'].shape[0] or y < 0 or y >= adatasub.layers['watershed_labels'].shape[1]:
                                continue
                            idx_nb = int(math.floor(x / downrs) * math.ceil(patchsizey / downrs) + math.floor(y / downrs))
                            if idx_nb >= 0 and idx_nb < all_exp_merged_bins.shape[0] and np.sum(all_exp_merged_bins[idx_nb, :]) > 0:
                                x_train_sample.append(all_exp_merged_bins[idx_nb, :])
                                x_train_pos_sample.append([x, y])
                                #加入9*9图像展成的向量
                                #x_train_img_sample.append(crop_and_flatten(image_array,[x,y]))
                        if len(x_train_sample) < n_neighbor:
                            continue
                        x_train_bg_tmp.append(x_train_sample)
                        if len(x_train_bg_tmp) > 500:
                            x_train_bg.extend(x_train_bg_tmp)
                            x_train_bg_tmp = []
                        #print('len(x_train_bg_tmp)',len(x_train_bg_tmp))
                        x_train_pos_bg.append(x_train_pos_sample)
                        x_train_img_bg.append(x_train_img_sample)
                        y_train_bg.append(y_train_sample)
                        y_binary_train_bg.append(0)
                        #print(np.sum(posexp[str(i) + ':' + str(j)]), adatasub.X[i,j])
                        #方法一切割：以最左上角采样点的坐标为patch的左上角坐标，切割预定尺寸的                        
                        # percentage_inimg=cut_image(i,j,stain_image,x_train_pos_sample,w,h,'trainfig')
                        # list_percentage_inimg2.append(percentage_inimg)
                        #方法二切割：切割采样点周围预定圈数的（不考虑边角版）
                        # img_patch_lefttopx,img_patch_lefttopy=i-downrs*n,j-downrs*n
                        # if img_patch_lefttopx < 0 or img_patch_lefttopx+2*n*downrs >= adatasub.layers['watershed_labels'].shape[0] or img_patch_lefttopy < 0 or img_patch_lefttopy+2*n*downrs >= adatasub.layers['watershed_labels'].shape[1]:
                        #     continue
                        # percentage_inimg=cut_image2(i,j,stain_image,x_train_pos_sample,n,downrs,'trainfig')
                        # list_percentage_inimg2.append(percentage_inimg)                    

                    else:
                        x_test_sample = [all_exp_merged_bins[idx, :]]
                        x_test_pos_sample = [[i, j]]
                        #加入9*9图像展成的向量
                        x_test_img_sample=[crop_and_flatten(image_array,[i,j])]
                        for dx, dy in offsets:
                            if len(x_test_sample) == n_neighbor:
                                break
                            x = i + dx
                            y = j + dy
                            exp_merge = np.zeros(len(selected_index))
                            if x < 0 or x >= adatasub.layers['watershed_labels'].shape[0] or y < 0 or y >= adatasub.layers['watershed_labels'].shape[1]:
                                continue
                            idx_nb = int(math.floor(x / downrs) * math.ceil(patchsizey / downrs) + math.floor(y / downrs))
                            if idx_nb >= 0 and idx_nb < all_exp_merged_bins.shape[0] and np.sum(all_exp_merged_bins[idx_nb, :]) > 0:
                                x_test_sample.append(all_exp_merged_bins[idx_nb, :])
                                x_test_pos_sample.append([x, y])
                                #加入9*9图像展成的向量
                                #x_test_img_sample.append(crop_and_flatten(image_array,[x,y]))
                        if len(x_test_sample) < n_neighbor:
                            continue
                        x_test_tmp.append(x_test_sample)
                        if len(x_test_tmp) > 500:
                            x_test.extend(x_test_tmp)
                            x_test_tmp = []
                        x_test_pos.append(x_test_pos_sample)
                        x_test_img.append(x_test_img_sample)
                        #方法一切割：以最左上角采样点的坐标为patch的左上角坐标，切割预定尺寸的
                        # percentage_inimg=cut_image(i,j,stain_image,x_test_pos_sample,w,h,'testfig')
                        # list_percentage_inimg3.append(percentage_inimg)
                        #方法二切割：切割采样点周围预定圈数的（不考虑边角版）
                        # img_patch_lefttopx,img_patch_lefttopy=i-downrs*n,j-downrs*n
                        # if img_patch_lefttopx < 0 or img_patch_lefttopx+2*n*downrs >= adatasub.layers['watershed_labels'].shape[0] or img_patch_lefttopy < 0 or img_patch_lefttopy+2*n*downrs >= adatasub.layers['watershed_labels'].shape[1]:
                        #     continue
                        # percentage_inimg=cut_image2(i,j,stain_image,x_train_pos_sample,n,downrs,'trainfig')
                        # list_percentage_inimg3.append(percentage_inimg)                    

    # print('训练集正样本的覆盖率:')
    # rate(list_percentage_inimg)
    # print('训练集负样本的覆盖率：')
    # rate(list_percentage_inimg2)
    # print('测试集的覆盖率：')
    # rate(list_percentage_inimg3)
    # print('所有采样点的覆盖率：')
    # rate(list_percentage_inimg+list_percentage_inimg2+list_percentage_inimg3)
    # plt.hist(list_percentage_inimg,edgecolor='black')
    # plt.show()
    x_train.extend(x_train_tmp)
    x_train_bg.extend(x_train_bg_tmp)
    x_test.extend(x_test_tmp)

    x_train = np.array(x_train)
    x_train_pos = np.array(x_train_pos)
    x_train_img=np.array(x_train_img)
    y_train = np.vstack(y_train) #np.vstack在竖直方向上堆叠
    y_binary_train = np.array(y_binary_train)
    x_train_bg = np.array(x_train_bg)
    x_train_pos_bg = np.array(x_train_pos_bg)
    x_train_img_bg=np.array(x_train_img_bg)
    y_train_bg = np.vstack(y_train_bg)
    y_binary_train_bg = np.array(y_binary_train_bg)
    #将负样本点合并入正样本点所在的x_train，(从负样本集中随机取与正样本个数相同的样本点)
    bg_index = np.arange(len(x_train_bg))
    np.random.shuffle(bg_index)
    x_train = np.vstack((x_train, x_train_bg[bg_index[:len(x_train)]]))
    x_train_pos = np.vstack((x_train_pos, x_train_pos_bg[bg_index[:len(x_train_pos)]]))
    #加入一个图像的
    print('维度维度',x_train_img.shape,x_train_img_bg[bg_index[:len(x_train_img)]].shape)
    x_train_img=np.vstack((x_train_img, x_train_img_bg[bg_index[:len(x_train_img)]]))

    y_train = np.vstack((y_train, y_train_bg[bg_index[:len(y_train)]]))
    y_binary_train = np.hstack((y_binary_train, y_binary_train_bg[bg_index[:len(y_binary_train)]]))
    print('x_train.shape, x_train_pos.shape, x_train_img.shape,y_train.shape, y_binary_train.shape分别为')
    print(x_train.shape, x_train_pos.shape,x_train_img.shape, y_train.shape, y_binary_train.shape)

    x_test= np.array(x_test)
    x_test_pos = np.array(x_test_pos)
    x_test_img=np.array(x_test_img)
    print('x_test.shape, x_test_pos.shape,x_test_img.shape分别为\n',x_test.shape, x_test_pos.shape,x_test_img.shape)


    #print(len(x_train_pos_maxy),len(x_train_pos_miny),len(x_train_pos_minx),len(x_train_pos_maxx))
    #print(x_train_pos_size)

    np.savez_compressed('data/x_train{}_'.format(ver) + startx + ':' + starty + ':' + patchsize + ':' + patchsize + '.npz', x_train=x_train)
    np.savez_compressed('data/x_train_pos{}_'.format(ver) + startx + ':' + starty + ':' + patchsize + ':' + patchsize + '.npz', x_train_pos=x_train_pos)
    np.savez_compressed('data/x_train_img{}_'.format(ver) + startx + ':' + starty + ':' + patchsize + ':' + patchsize + '.npz', x_train_img=x_train_img)
    np.savez_compressed('data/y_train{}_'.format(ver) + startx + ':' + starty + ':' + patchsize + ':' + patchsize + '.npz', y_train=y_train)
    np.savez_compressed('data/y_binary_train{}_'.format(ver) + startx + ':' + starty + ':' + patchsize + ':' + patchsize + '.npz', y_binary_train=y_binary_train)
    np.savez_compressed('data/x_test{}_'.format(ver) + startx + ':' + starty + ':' + patchsize + ':' + patchsize + '.npz', x_test=x_test)
    np.savez_compressed('data/x_test_pos{}_'.format(ver) + startx + ':' + starty + ':' + patchsize + ':' + patchsize + '.npz', x_test_pos=x_test_pos)
    np.savez_compressed('data/x_test_img{}_'.format(ver) + startx + ':' + starty + ':' + patchsize + ':' + patchsize + '.npz', x_test_img=x_test_img)
