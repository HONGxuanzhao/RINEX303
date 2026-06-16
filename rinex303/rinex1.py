import math
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
# 频率 (Hz)
GF1 = 1575.42 * 1e6
GF2 = 1227.60 * 1e6
BF1 = 1561.098 * 1e6
BF2 = 1268.52 * 1e6
# 光速 (m/s)
C = 299792458.0
REQUIRED_OBS_GPS = ['C1C', 'L1C', 'C2W', 'L2W']
REQUIRED_OBS_BDS = ['C2I', 'L2I', 'C6I', 'L6I']
@dataclass
class EpochTime:
    year: int
    month: int
    day: int
    hour: int
    minute: int
    second: float
    num_sats: int = 0
    datetime_obj: datetime = field(init=False)  # Python datetime对象
    def __post_init__(self):
        sec = int(self.second)
        microsec = int((self.second - sec) * 1_000_000)
        if sec >= 60:  # 处理闰秒 (RINEX通常已处理)
            sec = 59
            microsec = 999999
        try:
            self.datetime_obj = datetime(self.year, self.month, self.day,
                                         self.hour, self.minute, sec, microsec,
                                         tzinfo=timezone.utc)
        except ValueError:
            print(
                f"警告: 修正无效的时间分量: {self.year}-{self.month}-{self.day} {self.hour}:{self.minute}:{self.second}")
            if self.minute == 59 and sec == 60:  # 常见的闰秒情况
                self.datetime_obj = datetime(self.year, self.month, self.day,
                                             self.hour, self.minute, 59, 999999,
                                             tzinfo=timezone.utc) + timedelta(seconds=1)
            else:
                corrected_dt = datetime(self.year, self.month, self.day, self.hour, self.minute, 0, 0,
                                        tzinfo=timezone.utc)
                corrected_dt += timedelta(seconds=self.second)
                self.datetime_obj = corrected_dt
@dataclass
class SatelliteData:
    epoch_time: EpochTime
    sat_id: str
    observations: dict = field(default_factory=dict)
    mw: float = float('nan')
    gf: float = float('nan')
    mw_diff: float = float('nan')
    gf_diff: float = float('nan')
    @property
    def gpst_sow(self):
        gps_epoch = datetime(1980, 1, 6, tzinfo=timezone.utc)
        time_diff = self.epoch_time.datetime_obj - gps_epoch
        days_into_week = (self.epoch_time.datetime_obj.weekday() + 1) % 7  # 0=周日, 1=周一,...
        sod = self.epoch_time.hour * 3600 + self.epoch_time.minute * 60 + self.epoch_time.second  # 当天秒数
        sow = days_into_week * 86400 + sod  # 周内秒
        return sow
def parse_float_obs(obs_str):
    if not obs_str or obs_str.isspace():
        return float('nan')
    try:
        return float(obs_str)
    except ValueError:
        return float('nan')
class RinexProcessor:
    def __init__(self, rinex_filepath, selected_gps_sats, selected_bds_sats):
        self.rinex_filepath = rinex_filepath
        self.selected_gps_sats = selected_gps_sats
        self.selected_bds_sats = selected_bds_sats
        self.obs_type_indices = {'G': {}, 'C': {}}
        self.system_obs_order = {'G': [], 'C': []}
        self.all_sat_data = {sat_id: [] for sat_id in selected_gps_sats + selected_bds_sats}
    def _parse_header(self, file_iter):
        for line in file_iter:
            if "SYS / # / OBS TYPES" in line:
                system_char = line[0]
                if system_char in ['G', 'C']:
                    parts = line.split()
                    num_obs = int(parts[1])
                    current_obs_types = []
                    obs_line_parts = parts[2:2 + num_obs]
                    current_obs_types.extend(obs_line_parts)
                    while len(current_obs_types) < num_obs:
                        line = next(file_iter).strip()
                        if "END OF HEADER" in line: break
                        # 续行通常从第6列开始
                        obs_line_parts = line[6:60].split()
                        current_obs_types.extend(obs_line_parts)
                        if len(current_obs_types) >= num_obs: break

                    self.system_obs_order[system_char] = current_obs_types[:num_obs]
                    for i, obs_code in enumerate(self.system_obs_order[system_char]):
                        self.obs_type_indices[system_char][obs_code] = i
            elif "END OF HEADER" in line:  # 文件头结束标志
                # 验证是否已获取所有必需的观测值类型
                for code in REQUIRED_OBS_GPS:
                    if code not in self.obs_type_indices['G']:
                        raise ValueError(f"GPS观测值类型 {code} 在RINEX头G中未找到。可用: {self.system_obs_order['G']}")
                for code in REQUIRED_OBS_BDS:
                    if code not in self.obs_type_indices['C']:
                        raise ValueError(f"BDS观测值类型 {code} 在RINEX头C中未找到。可用: {self.system_obs_order['C']}")
                return
        raise ValueError("RINEX文件头不完整或未找到 'END OF HEADER'。")
    def read_and_parse_data(self):
        with open(self.rinex_filepath, 'r') as f:
            file_iter = iter(f)
            self._parse_header(file_iter)  # 首先解析文件头
            current_epoch_time = None  # 当前历元时间
            for line in file_iter:
                line = line.rstrip('\n')  # 保留尾部空格用于固定宽度解析
                if line.startswith(">"):  # 历元标识符
                    parts = line.split()
                    year, month, day = int(parts[1]), int(parts[2]), int(parts[3])
                    hour, minute = int(parts[4]), int(parts[5])
                    second = float(parts[6])
                    num_sats = int(parts[8])
                    current_epoch_time = EpochTime(year, month, day, hour, minute, second, num_sats)
                elif current_epoch_time and len(line) > 3:  # 卫星观测数据行
                    sat_id = line[:3].strip()  # 例如 G01, C01
                    system_char = sat_id[0]  # G 或 C
                    is_selected_gps = system_char == 'G' and sat_id in self.selected_gps_sats
                    is_selected_bds = system_char == 'C' and sat_id in self.selected_bds_sats
                    if is_selected_gps or is_selected_bds:  # 如果是选定的卫星
                        sat_obs_data = SatelliteData(epoch_time=current_epoch_time, sat_id=sat_id)
                        obs_values_str = line[3:]  # 所有观测值的字符串
                        required_obs_list = REQUIRED_OBS_GPS if system_char == 'G' else REQUIRED_OBS_BDS
                        for req_obs_code in required_obs_list:  # 遍历所需的观测值类型
                            if req_obs_code in self.obs_type_indices[system_char]:
                                obs_idx = self.obs_type_indices[system_char][req_obs_code]  # 获取该类型在头部声明的索引
                                start_col = obs_idx * 16  # 每个观测值占16个字符
                                end_col = start_col + 14  # 数值部分占前14个字符
                                if len(obs_values_str) >= end_col:
                                    obs_val_str = obs_values_str[start_col:end_col].strip()
                                    sat_obs_data.observations[req_obs_code] = parse_float_obs(obs_val_str)
                                else:  # 数据不足
                                    sat_obs_data.observations[req_obs_code] = float('nan')
                            else:
                                # 这种情况应该在头部验证时被捕获，作为安全措施
                                print(f"警告: 所需观测值代码 {req_obs_code} (卫星 {sat_id}) 未在头部映射中定义。")
                                sat_obs_data.observations[req_obs_code] = float('nan')
                        self.all_sat_data[sat_id].append(sat_obs_data)
        return self.all_sat_data
    def calculate_combinations(self):
        for sat_id, data_list in self.all_sat_data.items():  # 遍历每颗卫星的数据列表
            system_char = sat_id[0]
            for i, sat_data in enumerate(data_list):  # 遍历该卫星的每个历元数据
                obs = sat_data.observations  # 当前历元的观测值
                if system_char == 'G':  # GPS卫星
                    C1C = obs.get('C1C', float('nan'))
                    L1C = obs.get('L1C', float('nan'))  # 单位: 周
                    C2W = obs.get('C2W', float('nan'))
                    L2W = obs.get('L2W', float('nan'))  # 单位: 周
                    # GF 组合 (伪距)
                    if not (math.isnan(C1C) or math.isnan(C2W)):
                        sat_data.gf = C1C - C2W
                    # MW 组合
                    lambda1 = C / GF1  # L1波长
                    lambda2 = C / GF2  # L2波长
                    if not any(map(math.isnan, [L1C, L2W, C1C, C2W])):
                        # MW = (L1_周数*lambda1 - L2_周数*lambda2) - ( (GF1*C1C + GF2*C2W) / (GF1+GF2) )
                        # 这是 L_wl - P_nl 的形式，单位是米
                        sat_data.mw = (L1C * lambda1 - L2W * lambda2) - ((GF1 * C1C + GF2 * C2W) / (GF1 + GF2))
                elif system_char == 'C':  # BDS卫星
                    C2I = obs.get('C2I', float('nan'))  # B1I伪距
                    L2I = obs.get('L2I', float('nan'))  # B1I载波相位 (周)
                    C6I = obs.get('C6I', float('nan'))  # B3I伪距
                    L6I = obs.get('L6I', float('nan'))  # B3I载波相位 (周)
                    # GF 组合
                    if not (math.isnan(C2I) or math.isnan(C6I)):
                        sat_data.gf = C2I - C6I
                    # MW 组合
                    lambda_B1I = C / BF1  # B1I波长
                    lambda_B3I = C / BF2  # B3I波长
                    if not any(map(math.isnan, [L2I, L6I, C2I, C6I])):
                        sat_data.mw = (L2I * lambda_B1I - L6I * lambda_B3I) - ((BF1 * C2I + BF2 * C6I) / (BF1 + BF2))
                # 历元间差分
                if i > 0:  # 从第二个历元开始
                    prev_data = data_list[i - 1]  # 上一个历元的数据
                    if not math.isnan(sat_data.mw) and not math.isnan(prev_data.mw):
                        sat_data.mw_diff = sat_data.mw - prev_data.mw
                    if not math.isnan(sat_data.gf) and not math.isnan(prev_data.gf):
                        sat_data.gf_diff = sat_data.gf - prev_data.gf

        return self.all_sat_data
def plot_results(processed_data):
    for sat_id, data_list in processed_data.items():
        if not data_list:  # 如果该卫星没有数据
            print(f"卫星 {sat_id} 没有数据可供绘制。")
            continue
        times = [d.epoch_time.datetime_obj for d in data_list]  # 提取时间序列
        gf_values = [d.gf for d in data_list]
        mw_values = [d.mw for d in data_list]
        gf_diff_values = [d.gf_diff for d in data_list]
        mw_diff_values = [d.mw_diff for d in data_list]
        fig, axs = plt.subplots(4, 1, figsize=(15, 20), sharex=True)  # 创建4个子图，共享X轴
        fig.suptitle(f" {sat_id}", fontsize=16)  # 总标题
        # GF 图
        axs[0].plot(times, gf_values, marker='.', linestyle='-', label='GF (C1-C2 / C2I-C6I)')
        axs[0].set_ylabel("GF  (m)")
        axs[0].legend()
        axs[0].grid(True)
        # MW 图
        axs[1].plot(times, mw_values, marker='.', linestyle='-', color='orange', label='MW')
        axs[1].set_ylabel("MW  (m)")  # MW组合的单位是米
        axs[1].legend()
        axs[1].grid(True)
        # GF 差分图
        axs[2].plot(times, gf_diff_values, marker='.', linestyle='-', color='green', label='Diff(GF)')
        axs[2].set_ylabel("GF chafen (m)")
        axs[2].legend()
        axs[2].grid(True)
        # MW 差分图
        axs[3].plot(times, mw_diff_values, marker='.', linestyle='-', color='red', label='Diff(MW)')
        axs[3].set_ylabel("MW chafen (m)")
        axs[3].legend()
        axs[3].grid(True)
        # 格式化X轴显示时间
        formatter = mdates.DateFormatter('%H:%M:%S')
        plt.gca().xaxis.set_major_formatter(formatter)
        plt.xlabel(f"time ({times[0].strftime('%Y-%m-%d') if times else 'N/A'})")
        fig.autofmt_xdate()  # 自动调整X轴标签以避免重叠
        plt.tight_layout(rect=[0, 0, 1, 0.96])  # 调整布局为总标题留出空间
        plt.show()  # 显示图像
if __name__ == "__main__":
    rinex_file = "E:/GPS/JFNG00CHN_R_20200010000_01D_30S_MO.20o"
    SELECTED_GPS_SATS = ["G01", "G07", "G13", "G17", "G25"]
    SELECTED_BDS_SATS = ["C01", "C02",  # GEO
                         "C06", "C07",  # IGSO
                         "C11", "C12"]  # MEO
    print(f"RINEX: {rinex_file}")
    print(f"GPS: {SELECTED_GPS_SATS}")
    print(f"BDS: {SELECTED_BDS_SATS}")
    try:
        processor = RinexProcessor(rinex_file, SELECTED_GPS_SATS, SELECTED_BDS_SATS)
        parsed_data = processor.read_and_parse_data()  # 解析数据
        print("\n已选定卫星的解析数据统计:")
        for sat_id, data_entries in parsed_data.items():
            if data_entries:
                print(f"  {sat_id}: {len(data_entries)} 个历元")
            else:
                print(f"  {sat_id}: 未找到/解析到数据。")
        if not any(parsed_data.values()):
            print("\n未解析到任何选定卫星的数据。正在退出。")
        else:
            print("\n正在计算组合值...")
            processed_data_with_combinations = processor.calculate_combinations()

            print("\n正在绘制结果图...")
            plot_results(processed_data_with_combinations)  # 绘制结果
            print("\n处理完成。请查看生成的图像。")
    except FileNotFoundError:
        print(f"错误: RINEX文件 '{rinex_file}' 未找到。")
    except ValueError as e:
        print(f"处理过程中发生错误: {e}")
    except Exception as e:
        print(f"发生意外错误: {e}")