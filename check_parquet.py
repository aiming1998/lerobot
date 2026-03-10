from select import epoll

import glob
import os

import pyarrow.parquet as pq
import pyarrow.types as patypes
import numpy as np
import cv2

def show_parquet(file_path, n_samples=3):
    parquet_file = pq.ParquetFile(file_path)
    schema = parquet_file.schema.to_arrow_schema()

    # 打印 schema 结构
    def print_field(field, prefix=''):
        name = prefix + field.name
        ty = field.type
        if patypes.is_struct(ty):
            print(f'{name} : struct')
            for subfield in ty:
                print_field(subfield, prefix=name + '.')
        else:
            print(f'{name} : {ty}')

    print("---- Schema ----")
    for field in schema:
        print_field(field)

    print("\n---- Sample data (first {} rows) ----".format(n_samples))
    table = pq.read_table(file_path, columns=[field.name for field in schema])
    df = table.to_pandas()

    # 只打印前 n_samples 条记录的部分列，避免输出太大
    cols_to_show = df.columns[:min(5, len(df.columns))]
    print(df[cols_to_show].head(n_samples))

    # 如果想打印某些 struct 或 binary 字段的具体内容，可以单独访问
    # 比如打印 image.path 或 wrist_image.path 的前几条
    # img_pyquet_decode(df)
    breakpoint()
    

    if 'image.path' in df.columns:
        print("\nimage.path samples:")
        print(df['image.path'].head(n_samples))
    if 'wrist_image.path' in df.columns:
        print("\nwrist_image.path samples:")
        print(df['wrist_image.path'].head(n_samples))



def img_pyquet_decode(df):
    #image
    buf = np.frombuffer(df["/observations/images/cam_high"][0], dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    # cv2.imwrite("./test.png",img)
    #depth
    buf = np.frombuffer(df[f'/observations/images_depth/cam_high'][0], dtype=np.uint8)
    depth_img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)  # 保留原类型 uint16
    print(depth_img.max())
    print(depth_img.min())

    #action 

    eepose = df[f'/observations/eepose'][0]
    state = df[f'/observations/qpos'][0]

    col = f'/observations/qpos'

    # 找第6个元素最大值所在的行索引
    idx = df[col].apply(lambda x: x[-1]).idxmax()
    idx = df[col].apply(lambda x: x[-1]).idxmin()
    row = df.loc[idx, col]

    breakpoint()



def save_raw_bytes_as_png(parquet_path, frame_index=0, output_path='frame0.png', field='image.bytes', 
                         height=480, width=640, channels=3):
    table = pq.read_table(parquet_path, columns=[field])
    df = table.to_pandas()

    img_bytes = df.iloc[frame_index][field]

    # 从bytes转numpy数组
    img_np = np.frombuffer(img_bytes, dtype=np.uint8).reshape((height, width, channels))

    # 转为PIL Image
    image = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)  # OpenCV uses BGR by default
    cv2.imwrite(output_path, image)
    print(f"Saved frame {frame_index} raw bytes from '{field}' to '{output_path}'")





if __name__ == "__main__":

    # 使用示例：
    # episode_path = "/limx_jeff/tos/users/liyinhao/projects/openpi/datasets/physical-intelligence/libero/data/chunk-001/episode_001127.parquet"
    # episode_path = "/limx_jeff/tos/limx_mani_data/raw_data/RealRobot_DA_D03_03_lerobot/20250704/20250704_put_chicken_in_bag_dual_arm_001/data/chunk-000/episode_000000.parquet"
    # episode_path = "/root/code/dataloop/episode_1.parquet"
    # episode_path = "/limx_jeff/tos/limx_mani_data/raw_data/Roboverse/parqut_mp4_0827/CoverSkillet/episode_0/episode_0.parquet"
    # episode_path = "/limx_embop/tos/users/aiming/data_20260126/20251204_20251218_01_4090_pick_e2e/meta/episodes/chunk-000/file-000.parquet"

    # episode_path = "/limx_embop/tos/users/aiming/data_20260126/20251218_20251218_01_4090_test_e2e_mini/meta/tasks.parquet"

    episode_path = "/limx/tos/users/aiming/data_20260126/20251204_20251218_01_4090_pick10_progress_e2e_all_V3_clip/data/chunk-000/file-000.parquet"
    # episode_path = "/limx_embop/tos/limx_mani_data/raw_data/RealRobot_AgileX_aloha/20251216/fold_fabric_agilex_aloha_02/episode_89.parquet"
    # episode_path = "/limx_embop/tos/limx_mani_data/raw_data/RealRobot_AgileX_aloha/20251125/fold_fabric_agilex_aloha_02/episode_0.parquet"
    # episode_path = "/root/code/DataLoop/episode_2.parquet"
    # episode_path = "/limx_embop/tos/users/sober/data/dagger_sober/data_buffer/fold_towels/20251225/test/gr00t_best/episode_000/episode_000.parquet"
    show_parquet(episode_path)

    # save_raw_bytes_as_png(episode_path, frame_index=0)
    
    # root_path = "/limx_jeff/tos/limx_mani_data/raw_data/RealRobot_D0303"
    # check_and_delete_bad_hdf5(root_path,delete=False)


    # episode_path = "/limx_jeff/tos/limx_mani_data/raw_data/RealRobot_AgileX_aloha/20250614/20250614_put_toy_in_bag_agilex_aloha_02/episode_0.hdf5"
    # episode_path = "/limx_jeff/tos/limx_mani_data/raw_data/RealRobot_AgileX_aloha/20250614/20250614_put_toy_in_bag_agilex_aloha_02/episode_1.hdf5"
    # episode_path = "/limx_jeff/tos/limx_mani_data/raw_data/RealRobot_AgileX_aloha/20250627/20250627_put_toy_in_bag_agilex_aloha_02/episode_0.hdf5"
    # episode_path = "/limx_jeff/tos/users/aiming/data_0710/d0303_data_001/20250710/put_chicken_in_bag_dual_arm/episode_2.hdf5"
    # episode_path = "/limx_jeff/tos/limx_mani_data/raw_data/RealRobot_AgileX_aloha/20250701/slide_box_two_arm_400_right_left_red_agilex_aloha_01/episode_0.hdf5"
    # episode_path = "/limx_jeff/tos/limx_mani_data/raw_data/RealRobot_D0303/20250712/put_joys_into_bag_dual_arm_001/episode_21.hdf5"
    # episode_path = "/limx_jeff/tos/limx_mani_data/raw_data/Roboverse/PickBanana/episode_847.hdf5"
    # episode_path = "/limx_jeff/tos/limx_mani_data/raw_data/RealRobot_UR3/20250512/prepare_the_plates_one_ur3/episode_0.hdf5"
    # episode_path = "/limx_embop/tos/limx_mani_data/raw_data/EgoDex_new/part1/charge_uncharge_device/100.hdf5"
    # episode_path = "/limx_embop/tos/users/aiming/20250925_table_cloth_agilex_aloha_02/episode_0.hdf5"
    # show_hdf5(episode_path)
    

    
