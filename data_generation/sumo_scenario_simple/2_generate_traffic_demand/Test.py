#   grrgGrgrrggG
#   grrgGrgrrgGr
#   grrgGrgrrggG


import pandas as pd
import os

# 定义文件路径
segment_file_path = "5_traffic_pathSegment_mapping.csv"  # 待处理的文件
light_connections_path = "4_traffic_light_connections.csv"  # 信号灯映射文件

# 读取数据
try:
    segment_df = pd.read_csv(segment_file_path)
    light_connections_df = pd.read_csv(light_connections_path)
except Exception as e:
    print(f"文件读取失败: {e}")
    exit(1)

# 创建Light与LightID的映射
light_to_id = dict(zip(light_connections_df['Light'], light_connections_df['LightID']))

# 创建路段和路段ID的映射
segment_to_id = {}
for _, row in segment_df.iterrows():
    segment = row['Segment']
    segment_id = row['SegmentID']
    if segment not in segment_to_id:
        segment_to_id[segment] = segment_id

# 存储处理过的路径，避免重复处理相同的路径
processed_paths = {}

# 存储新数据
new_rows = []

for _, row in segment_df.iterrows():
    path_id = row['PathID']
    path = row['Path']
    complete_path = row['CompletePath']

    # 如果路径已经处理过，跳过
    if path_id in processed_paths:
        continue

    # 标记为已处理
    processed_paths[path_id] = True

    # 处理CompletePath，分割为单独的元素
    elements = complete_path.split()

    # 遍历每个元素，重建表格
    order_info = 0
    for element in elements:
        if len(element) == 4:  # 如果是路段
            segment_id = segment_to_id.get(element, -1)  # 从映射中查找路段ID
            new_rows.append({
                'PathID': path_id,
                'SegmentID': segment_id,
                'LightID': -1,
                'OrderInfo': order_info,
                'ElementType': 'Segment',
                'CompletePath': complete_path,
                'Segment': element,
                'Light': -1,
                'Path': path
            })
        elif len(element) == 2:  # 如果是信号灯
            # 查找信号灯ID
            light_id = light_to_id.get(element)
            if light_id is None:  # 如果找不到LightID，输出警告信息
                print(f"警告：信号灯 '{element}' 未在 4_traffic_light_connections.csv 中找到对应的 LightID")
                light_id = -1  # 设置为默认值

            new_rows.append({
                'PathID': path_id,
                'SegmentID': -1,  # 路段ID应为-1
                'LightID': light_id,
                'OrderInfo': order_info,
                'ElementType': 'Light',
                'CompletePath': complete_path,
                'Segment': -1,  # 路段应为-1
                'Light': element,
                'Path': path
            })
        else:
            print(f"未知的元素类型：{element}")
            continue

        # 更新OrderInfo
        order_info += 1

# 创建新的DataFrame
new_segment_df = pd.DataFrame(new_rows)

# 调整列的顺序
column_order = ['PathID', 'SegmentID', 'LightID', 'OrderInfo', 'ElementType', 'CompletePath', 'Segment', 'Light', 'Path']
new_segment_df = new_segment_df[column_order]

# 保存结果
output_file_path = "5_traffic_pathSegment_mapping_processed.csv"
try:
    new_segment_df.to_csv(output_file_path, index=False)
    print(f"文件已处理完成并保存到 {output_file_path}")
except Exception as e:
    print(f"文件保存失败: {e}")
