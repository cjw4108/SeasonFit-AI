import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns

st.set_page_config(page_title="FashionFit AI", page_icon="👗", layout="wide")

plt.rcParams['axes.unicode_minus'] = False
base_dir = os.path.dirname(os.path.abspath(__file__))
font_path = os.path.join(base_dir, 'fonts', 'NanumGothic.ttf')
if os.path.exists(font_path):
    fm.fontManager.addfont(font_path)
    plt.rcParams['font.family'] = 'NanumGothic'
else:
    for font in ['Malgun Gothic', 'AppleGothic', 'DejaVu Sans']:
        if font in [f.name for f in fm.fontManager.ttflist]:
            plt.rcParams['font.family'] = font
            break

pkl_path = os.path.join(base_dir, 'model', 'fashion_fit_model.pkl')
with open(pkl_path, 'rb') as f:
    data = pickle.load(f)

model = data['rf']
le_season = data['le_season']
le_colour = data['le_colour']
le_garment = data['le_garment']
le_group = data['le_group']
combo = data['combo']
season_list = data['season_order']
colour_season = data['colour_season']
garment_season = data['garment_season']
acc = data['acc']
cv = data['cv']

SEASON_EMOJI = {'Spring': '🌸', 'Summer': '☀️', 'Fall': '🍂', 'Winter': '❄️'}
SEASON_COLOR = {'Spring': '#d4edda', 'Summer': '#fff3cd', 'Fall': '#ffe5d0', 'Winter': '#d0e8ff'}
SEASON_KOR = {'Spring': '봄', 'Summer': '여름', 'Fall': '가을', 'Winter': '겨울'}

GARMENT_KOR = {
    'Jersey Fancy': '디자인 티셔츠', 'Jersey Basic': '기본 티셔츠',
    'Knitwear': '니트', 'Trousers': '바지', 'Blouses': '블라우스',
    'Dresses Ladies': '원피스', 'Outdoor': '아우터',
    'Trousers Denim': '데님 팬츠', 'Swimwear': '수영복',
    'Socks and Tights': '양말/스타킹', 'Shirts': '셔츠',
    'Skirts': '스커트', 'Shorts': '반바지',
    'Accessories': '액세서리', 'Under-, Nightwear': '이너웨어',
}
GROUP_KOR = {
    'Garment Upper body': '상의', 'Garment Lower body': '하의',
    'Garment Full body': '원피스/전신', 'Swimwear': '수영복',
    'Accessories': '액세서리', 'Underwear': '이너웨어',
}
GARMENT_BY_GROUP = {
    'Garment Upper body': ['Jersey Fancy', 'Jersey Basic', 'Blouses', 'Shirts', 'Knitwear', 'Outdoor'],
    'Garment Lower body': ['Trousers', 'Trousers Denim', 'Skirts', 'Shorts', 'Socks and Tights'],
    'Garment Full body' : ['Dresses Ladies'],
    'Swimwear'          : ['Swimwear'],
    'Accessories'       : ['Accessories'],
    'Underwear'         : ['Under-, Nightwear'],
}

COLOUR_MAP = {
    'Black': 'black', 'White': 'white', 'Blue': 'blue',
    'Grey': 'grey', 'Pink': 'pink', 'Red': 'red',
    'Beige': 'beige', 'Green': 'green', 'Yellow': 'yellow',
    'Orange': 'orange', 'Brown': 'brown', 'Metal': 'silver',
    'Turquoise': 'turquoise', 'Mole': '#A0896A', 'Lilac Purple': 'plum',
    'Khaki green': 'darkkhaki',
}
DARK_COLOURS = {'Black', 'Blue', 'Green', 'Brown', 'Red', 'Turquoise', 'Khaki green', 'Mole', 'Lilac Purple'}


def get_popularity(season, group, garment, colour):
    s   = le_season.transform([season])[0]
    g   = le_group.transform([group])[0]
    gar = le_garment.transform([garment])[0]
    c   = le_colour.transform([colour])[0]
    prob = model.predict_proba(np.array([[s, g, gar, c]]))[0][1]
    return prob


def get_percentile(season, group, garment, colour):
    season_group_data = combo[
        (combo['season'] == season) &
        (combo['product_group_name'] == group)
    ]
    total_sales = season_group_data['sales'].sum()
    match = combo[
        (combo['season'] == season) &
        (combo['product_group_name'] == group) &
        (combo['garment_group_name'] == garment) &
        (combo['perceived_colour_master_name'] == colour)
    ]
    if not match.empty:
        sales_val = match['sales'].values[0]
        return sales_val, total_sales
    return None, None


def get_popular_list(season, group=None, top_n=10):
    mask = (combo['season'] == season) & (combo['popular'] == 1)
    if group:
        mask &= (combo['product_group_name'] == group)
    result = combo[mask].nlargest(top_n, 'sales')[
        ['garment_group_name', 'perceived_colour_master_name', 'sales']
    ].copy()
    result.columns = ['종류', '색상', '판매량']
    result['종류'] = result['종류'].map(lambda x: GARMENT_KOR.get(x, x))
    return result.reset_index(drop=True)


def show_colour(colour, prob=None):
    hex_c = COLOUR_MAP.get(colour, '#cccccc')
    txt_c = '#fff' if colour in DARK_COLOURS else '#333'
    label = colour + (f" &nbsp; {prob*100:.1f}%" if prob is not None else "")
    st.markdown(
        f"<div style='background:{hex_c}; color:{txt_c}; padding:0.4rem 1rem; "
        f"border-radius:6px; margin-bottom:4px; font-weight:bold; font-size:0.9rem;'>"
        f"{label}</div>", unsafe_allow_html=True
    )


st.title("👗 FashionFit AI")
st.caption("H&M 실제 구매 데이터 기반 · 계절별 인기 패션 트렌드 예측 서비스")
st.divider()

tab1, tab2, tab3 = st.tabs(["고객 추천", "디자이너 트렌드", "매장 디스플레이"])


with tab1:
    st.subheader("맞춤 패션 트렌드 추천")
    st.caption("내가 고른 패션 아이템, 지금 유행일까요?")

    col_in, col_out = st.columns([1, 2])

    with col_in:
        season = st.selectbox("계절", season_list,
                              format_func=lambda s: f"{SEASON_EMOJI[s]} {SEASON_KOR[s]}", key='t1_s')
        group = st.selectbox("카테고리", le_group.classes_.tolist(),
                             format_func=lambda g: GROUP_KOR.get(g, g), key='t1_g')
        gar_list = [g for g in GARMENT_BY_GROUP.get(group, []) if g in le_garment.classes_]
        garment = st.selectbox("종류", gar_list,
                               format_func=lambda g: GARMENT_KOR.get(g, g), key='t1_gar')
        colour = st.selectbox("색상", sorted(le_colour.classes_.tolist()), key='t1_c')
        btn1 = st.button("확인", use_container_width=True, key='t1_btn')

    with col_out:
        if btn1:
            prob = get_popularity(season, group, garment, colour)
            is_popular = prob >= 0.5
            sales_val, total_sales = get_percentile(season, group, garment, colour)

            season_kor = SEASON_KOR[season]
            group_kor = GROUP_KOR.get(group, group)
            garment_kor = GARMENT_KOR.get(garment, garment)
            icon = '🔥' if is_popular else '❄️'
            bg = SEASON_COLOR[season]
            hex_c = COLOUR_MAP.get(colour, '#cccccc')
            txt_c = '#fff' if colour in DARK_COLOURS else '#333'

            if sales_val is not None:
                sub_text = (
                    f"{season_kor} 시즌 {group_kor} 중 {garment_kor} 전체 판매량 {int(total_sales)}건 중 "
                    f"{int(sales_val)}건 판매로 "
                    f"<span style='color:{'red' if is_popular else 'blue'};'>"
                    f"{'상위 30%' if is_popular else '하위 70%'}</span> 구간에 해당합니다"
                )
            else:
                sub_text = f"인기 확률 {prob*100:.1f}%"

            st.markdown(
                f"<div style='background:{bg}; padding:1.2rem 1.5rem; border-radius:10px; margin-bottom:1rem;'>"
                f"<div style='font-size:1.1rem;'>"
                f"선택하신 <b>{group_kor}</b>의 "
                f"<span style='background:{hex_c}; color:{txt_c}; padding:0.1rem 0.5rem; border-radius:4px;'><b>{colour}</b></span>"
                f" 컬러 <b>{garment_kor}</b>은(는) "
                f"<b>{season_kor}</b> 시즌의 <b>{'인기 조합' if is_popular else '비인기 조합'}</b>입니다! {icon}"
                f"</div>"
                f"<div style='font-size:0.85rem; color:#555; margin-top:0.5rem;'>{sub_text}</div>"
                f"</div>", unsafe_allow_html=True
            )

            st.markdown(f"**{season_kor} 시즌 인기 조합 Top 10**")
            pop_list = get_popular_list(season, group, top_n=10)
            for i, row in pop_list.iterrows():
                is_selected = (row['종류'] == garment_kor and row['색상'] == colour)
                border = '2px solid #333' if is_selected else '1px solid #eee'
                st.markdown(
                    f"<div style='padding:0.4rem 1rem; margin-bottom:4px; border-radius:6px; "
                    f"border:{border}; display:flex; align-items:center; gap:0.8rem;'>"
                    f"<span style='color:#999; font-size:0.85rem;'>#{i+1}</span>"
                    f"<span>{row['종류']}</span>"
                    f"<span style='font-size:0.85rem;'>{row['색상']}</span>"
                    f"<span style='color:#999; font-size:0.85rem; margin-left:auto;'>{row['판매량']}건</span>"
                    f"</div>", unsafe_allow_html=True
                )

            colour_season_kor = colour_season.copy()
            colour_season_kor.index = [SEASON_KOR.get(s, s) for s in colour_season_kor.index]
            fig, ax = plt.subplots(figsize=(14, 5))
            sns.heatmap(colour_season_kor, annot=True, fmt='d', cmap='YlOrRd',
                        linewidths=0.5, ax=ax, cbar_kws={'label': '구매 건수'})
            ax.set_title('계절별 색상 구매 히트맵', fontsize=14, fontweight='bold')
            ax.set_xlabel('색상')
            ax.set_ylabel('계절')
            plt.xticks(rotation=30, ha='right')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)


with tab2:
    st.subheader("디자이너를 위한 계절 트렌드 분석")
    st.caption("계절과 의류를 선택하면 어떤 색상 조합이 수요가 많은지 분석해드려요.")

    col_in, col_out = st.columns([1, 3])

    with col_in:
        season2 = st.selectbox("계절", season_list,
                               format_func=lambda s: f"{SEASON_EMOJI[s]} {SEASON_KOR[s]}", key='t2_s')
        group2 = st.selectbox("카테고리", le_group.classes_.tolist(),
                              format_func=lambda g: GROUP_KOR.get(g, g), key='t2_g')
        gar_list2 = [g for g in GARMENT_BY_GROUP.get(group2, []) if g in le_garment.classes_]
        garment2 = st.selectbox("종류", gar_list2,
                                format_func=lambda g: GARMENT_KOR.get(g, g), key='t2_gar')
        btn2 = st.button("분석", use_container_width=True, key='t2_btn')

    with col_out:
        if btn2:
            garment2_kor = GARMENT_KOR.get(garment2, garment2)
            season2_kor = SEASON_KOR[season2]
            st.markdown(f"**{season2_kor} · {garment2_kor} 트렌드**")

            garment_data = combo[
                (combo['season'] == season2) &
                (combo['garment_group_name'] == garment2)
            ][['perceived_colour_master_name', 'sales', 'popular']].sort_values('sales', ascending=False)

            if garment_data.empty:
                st.warning("해당 조합의 데이터가 없어요.")
            else:
                d1, d2 = st.columns(2)
                with d1:
                    st.markdown("**🔥 인기 색상**")
                    for _, row in garment_data[garment_data['popular'] == 1].iterrows():
                        p = get_popularity(season2, group2, garment2, row['perceived_colour_master_name'])
                        show_colour(row['perceived_colour_master_name'], p)
                with d2:
                    st.markdown("**❄️ 비인기 색상**")
                    for _, row in garment_data[garment_data['popular'] == 0].head(6).iterrows():
                        show_colour(row['perceived_colour_master_name'])

                garment_season_kor = garment_season.copy()
                garment_season_kor.index = [SEASON_KOR.get(s, s) for s in garment_season_kor.index]
                garment_season_kor.columns = [GARMENT_KOR.get(c, c) for c in garment_season_kor.columns]
                fig, ax = plt.subplots(figsize=(14, 6))
                garment_season_kor.T.plot(kind='bar', ax=ax,
                                          color=['#90EE90', '#FFD700', '#D2691E', '#87CEEB'], edgecolor='white')
                ax.set_title('계절별 의류 카테고리 수요', fontsize=14, fontweight='bold')
                ax.set_xlabel('의류 카테고리')
                ax.set_ylabel('구매 건수')
                ax.tick_params(axis='x', rotation=30)
                ax.legend(title='계절')
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            colour_season_kor = colour_season.copy()
            colour_season_kor.index = [SEASON_KOR.get(s, s) for s in colour_season_kor.index]
            fig, ax = plt.subplots(figsize=(14, 5))
            sns.heatmap(colour_season_kor, annot=True, fmt='d', cmap='YlOrRd',
                        linewidths=0.5, ax=ax, cbar_kws={'label': '구매 건수'})
            ax.set_title('계절별 색상 구매 히트맵', fontsize=14, fontweight='bold')
            ax.set_xlabel('색상')
            ax.set_ylabel('계절')
            plt.xticks(rotation=30, ha='right')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)


with tab3:
    st.subheader("매장 디스플레이(DP) 추천")
    st.caption("계절 트렌드 기반으로 어떤 조합을 디스플레이 하면 좋을지 추천해드려요.")

    col_in, col_out = st.columns([1, 3])

    with col_in:
        season3 = st.selectbox("계절", season_list,
                               format_func=lambda s: f"{SEASON_EMOJI[s]} {SEASON_KOR[s]}", key='t3_s')
        top_n = st.slider("추천 조합 수", 5, 20, 10, key='t3_n')
        btn3 = st.button("추천", use_container_width=True, key='t3_btn')

    with col_out:
        if btn3:
            season3_kor = SEASON_KOR[season3]
            st.markdown(f"**{season3_kor} 시즌 DP 추천**")

            popular = combo[
                (combo['season'] == season3) & (combo['popular'] == 1)
            ].nlargest(top_n, 'sales').copy()
            popular['카테고리'] = popular['product_group_name'].map(GROUP_KOR)
            popular['종류'] = popular['garment_group_name'].map(lambda x: GARMENT_KOR.get(x, x))
            popular['색상'] = popular['perceived_colour_master_name']

            guide = popular[['카테고리', '종류', '색상', 'sales']].rename(columns={'sales': '판매량'})
            guide.insert(0, '순위', range(1, len(guide) + 1))
            st.dataframe(guide, use_container_width=True, hide_index=True)

            popular['label'] = popular['종류'] + ' · ' + popular['색상']
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.barh(popular['label'], popular['sales'], color='steelblue', edgecolor='white')
            ax.set_xlabel('판매량')
            ax.set_title(f'{season3_kor} 시즌 인기 조합 판매량', fontweight='bold')
            ax.invert_yaxis()
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)


with st.sidebar:
    st.markdown("## ABOUT")
    st.markdown("계절별 인기 패션 조합을 예측하는 서비스입니다.")
    st.markdown(f"모델 정확도: **{acc*100:.1f}%**")
    st.divider()
    st.markdown("## GUIDE")
    st.markdown("🔍고객 추천 탭")
    st.markdown("계절·카테고리·색상을 골라보세요! 지금 시즌에 유행하는 조합인지 바로 확인할 수 있어요")
    st.markdown("🎨 디자이너 트렌드 탭")
    st.markdown("어떤 색상이 잘 팔리는지 궁금하다면 여기서 확인해보세요! 의류별 인기 색상과 시즌 트렌드를 한눈에 볼 수 있어요")
    st.markdown("🏪 매장 디스플레이 탭")
    st.markdown("이번 시즌 DP가 고민되시나요? 가장 많이 팔린 조합 순으로 배치를 추천해드려요")  
    st.divider()
    st.markdown("[![GitHub](https://img.shields.io/badge/GitHub-choi--ahyeon-181717?style=flat&logo=github)](https://github.com/choi-ahyeon)")