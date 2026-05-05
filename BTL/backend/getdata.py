import pandas as pd
import numpy as np
import re
df = pd.read_csv("VN_housing_dataset.csv")
' xoa cac dong trung du lieu'
df=df.drop_duplicates()
'xoa cac cot co so du lieu bi thieu lon hon 50%'
df.dropna(thresh=df.shape[1] - 5, inplace=True)
'xoa cac dong khong co gia'
df.dropna(subset=['Giá/m2'], inplace=True)
'dien thieu ten quan'
df.loc[48418, 'Quận'] = 'Thanh Trì'
df.loc[48418, 'Huyện'] = 'Ngọc Hồi'
'cac quan khong co huyen thi dien ten quan vao cot huyen'
df['Huyện'] = df['Huyện'].fillna(df['Quận'])
'cho thanh pho ve hanoi'
df["Tỉnh/Thành phố"]="Hà Nội"
'loai hinh nha o chuyen null chuyen thanh khong ro'
df["Loại hình nhà ở"] = df["Loại hình nhà ở"].fillna("Không rõ")
'giay to phap ty khong ro'
df['Giấy tờ pháp lý'] = df['Giấy tờ pháp lý'].fillna("Không rõ")
'so tang null cho thanh 2'
df['Số tầng'] = df['Số tầng'].fillna(2)
'so phong ngu cho 1'
df['Số phòng ngủ'] = df['Số phòng ngủ'].fillna('1')
'cot dai, rong xoa vi khong co co so de dien'
df=df.drop(columns=["Dài","Rộng"])
'chuan hoa ve dung kieu du lieu'
df['Ngày'] = pd.to_datetime(df['Ngày'])
df.loc[df['Số tầng']=='Nhiều hơn 10','Số tầng']=11
df['Số tầng'] = df['Số tầng'].astype(int)
df.loc[df["Số phòng ngủ"]=='nhiều hơn 10 phòng','Số phòng ngủ']='11'
df["Số phòng ngủ"]=df["Số phòng ngủ"].str.replace('phòng', '')
df["Số phòng ngủ"]=df["Số phòng ngủ"].astype(int)
df["Diện tích"]=df["Diện tích"].str.replace('m²', '')
df["Diện tích"]=df["Diện tích"].astype(float)
'xoa bo nhung dong bi nhap sai gia hoac dien tich'
min_=df['Diện tích'].quantile(0.0005)
max_=df['Diện tích'].quantile(0.9998)
df=df[df['Diện tích'] >= min_]
df=df[df['Diện tích'] <= max_]
'them cot don vi de chuyen don vi cua gia'
df['Đơn vị'] = df['Giá/m2'].apply(lambda x: re.findall(r'[^\d.,]+', x)[0])
df['Giá/m2']=df['Giá/m2'].str.replace('.', '')
df['Giá/m2']=df['Giá/m2'].str.replace(',', '.')
df['Giá/m2'] = df['Giá/m2'].str.replace('đ/m²', '').str.replace('triệu/m²', '').str.replace('tỷ/m²', '')
df["Giá/m2"]=df["Giá/m2"].astype(float)
def convert_price(row):
    if row['Đơn vị'] == ' tỷ/m²':
        return row['Giá/m2'] * 1000
    elif row['Đơn vị'] == ' đ/m²':
        return row['Giá/m2'] * 0.000001
    else:
        return row['Giá/m2']

df['Giá/m2'] = df.apply(convert_price, axis=1)
'chuyen xong xoa cot don vi'
df=df.drop(columns="Đơn vị")
df = df.rename(columns={'Giá/m2': 'Giá (triệu đồng/m2)'})
'loc lai gia nha dua vao quan'

df['Lower Bound'] = df.groupby(['Quận'])['Giá (triệu đồng/m2)'].transform(lambda x: x.quantile(0.25) - 1.5 * (x.quantile(0.75) - x.quantile(0.25)))
df['Upper Bound'] = df.groupby(['Quận'])['Giá (triệu đồng/m2)'].transform(lambda x: x.quantile(0.75) + 1.5 * (x.quantile(0.75) - x.quantile(0.25)))
df = df[(df['Giá (triệu đồng/m2)'] >= df['Lower Bound']) & (df['Giá (triệu đồng/m2)'] <= df['Upper Bound'])]
df = df.drop(['Lower Bound', 'Upper Bound'], axis=1)
df=df.drop_duplicates()
'bo cot ngay ra de loc lai du lieu trung'
df1=df.drop(columns="Ngày").drop_duplicates(keep='first')
df1["Ngày"]=df.loc[df1.index]["Ngày"]
df1['Quận'] = df1['Quận'].str.replace('Thị xã ', '').str.replace('Huyện ', '').str.replace('Quận ', '')
'chuan hoa loai nha o'
mapping = {
    'Nhà ngõ, hẻm': 1,
    'Nhà mặt phố, mặt tiền': 2,
    'Nhà biệt thự': 3,
    'Nhà phố liền kề': 4,
    'Không rõ': 5
}
df1['Loại hình nhà ở'] = df1['Loại hình nhà ở'].map(mapping)
'chuan hoa giay to phap ly'

legal_mapping = {
    'Đã có sổ': 1,
    'Không rõ': 2,
    'Đang chờ sổ': 3,
    'Giấy tờ khác': 4
}
df1['Giấy tờ pháp lý'] = df1['Giấy tờ pháp lý'].map(legal_mapping)

'tach cot ngay thang nam'
df1['Năm'] = df1['Ngày'].dt.year
df1['Tháng'] = df1['Ngày'].dt.month
df1['Ngày_trong_tháng'] = df1['Ngày'].dt.day

df1 = df1.drop(columns='Ngày')
df1 = df1.rename(columns={'Ngày_trong_tháng': 'Ngày'})
'xoa cot dia chi, chuan hoa lai'
df1 = df1.drop(columns=['Địa chỉ'])
df1 = df1.drop(columns=["Tỉnh/Thành phố"])
'chuan hoa quan ve so'
danh_sach_quan = sorted(df1['Quận'].unique().tolist())
quan_to_num = {quan: i for i, quan in enumerate(danh_sach_quan)}
df1['Quận'] = df1['Quận'].map(quan_to_num)
'chuan hoa huyen'
danh_sach_phuong = sorted(df1['Huyện'].unique().tolist())
phuong_mapping = {ten: i for i, ten in enumerate(danh_sach_phuong)}
df1['Huyện'] = df1['Huyện'].map(phuong_mapping)
