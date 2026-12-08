# 新旧知识库真实语音问答矩阵

运行目录：`outputs/voice_retrieval_matrix/20261203_real_final_v2`。
每格包含 60 个问题，每题执行 1 次真实音频输入和 MiniCPM 音频回答。

## 汇总

|知识库|问题组|模式|目标命中|全目标|事件链|文本全事实|音频全事实|端到端|平均检索|
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
|old|original|tfidf|77/80|57/60|60/60|56/60|51/60|51/60|1.98 ms|
|old|original|vector|77/80|57/60|60/60|57/60|53/60|53/60|26.18 ms|
|old|original|vector_split|79/80|59/60|60/60|58/60|56/60|56/60|12.17 ms|
|old|original|vector_rescue|77/80|57/60|60/60|57/60|54/60|53/60|17.44 ms|
|old|original|vector_split_rescue|80/80|60/60|60/60|59/60|53/60|53/60|19.39 ms|
|old|paraphrase|tfidf|59/80|40/60|60/60|40/60|38/60|36/60|1.76 ms|
|old|paraphrase|vector|71/80|52/60|60/60|48/60|46/60|46/60|18.11 ms|
|old|paraphrase|vector_split|74/80|54/60|60/60|49/60|46/60|46/60|16.43 ms|
|old|paraphrase|vector_rescue|73/80|53/60|60/60|49/60|46/60|46/60|17.72 ms|
|old|paraphrase|vector_split_rescue|74/80|54/60|60/60|49/60|45/60|45/60|36.65 ms|
|old|human_paraphrase|tfidf|53/80|34/60|60/60|35/60|34/60|32/60|1.81 ms|
|old|human_paraphrase|vector|71/80|51/60|60/60|48/60|45/60|45/60|16.15 ms|
|old|human_paraphrase|vector_split|73/80|53/60|60/60|48/60|46/60|46/60|20.95 ms|
|old|human_paraphrase|vector_rescue|72/80|52/60|60/60|49/60|47/60|46/60|35.30 ms|
|old|human_paraphrase|vector_split_rescue|73/80|53/60|60/60|48/60|44/60|44/60|19.25 ms|
|atomic|original|tfidf|73/80|53/60|60/60|53/60|51/60|50/60|2.11 ms|
|atomic|original|vector|78/80|58/60|60/60|55/60|53/60|52/60|17.02 ms|
|atomic|original|vector_split|79/80|59/60|60/60|59/60|55/60|54/60|17.38 ms|
|atomic|original|vector_rescue|78/80|58/60|60/60|55/60|52/60|51/60|13.50 ms|
|atomic|original|vector_split_rescue|79/80|59/60|60/60|59/60|56/60|55/60|13.93 ms|
|atomic|paraphrase|tfidf|72/80|52/60|60/60|47/60|44/60|44/60|2.20 ms|
|atomic|paraphrase|vector|75/80|55/60|60/60|48/60|46/60|46/60|13.14 ms|
|atomic|paraphrase|vector_split|80/80|60/60|60/60|54/60|51/60|51/60|20.97 ms|
|atomic|paraphrase|vector_rescue|75/80|55/60|60/60|48/60|44/60|44/60|27.09 ms|
|atomic|paraphrase|vector_split_rescue|80/80|60/60|60/60|54/60|50/60|50/60|16.45 ms|
|atomic|human_paraphrase|tfidf|62/80|42/60|60/60|35/60|33/60|33/60|2.29 ms|
|atomic|human_paraphrase|vector|73/80|53/60|60/60|46/60|43/60|43/60|17.24 ms|
|atomic|human_paraphrase|vector_split|78/80|58/60|60/60|53/60|52/60|52/60|11.94 ms|
|atomic|human_paraphrase|vector_rescue|73/80|53/60|60/60|46/60|45/60|45/60|28.18 ms|
|atomic|human_paraphrase|vector_split_rescue|78/80|58/60|60/60|53/60|50/60|50/60|19.31 ms|

## 新旧知识库端到端通过数

|问题组|模式|旧知识库|原子知识库|变化|
|---|---|---:|---:|---:|
|original|tfidf|51/60|50/60|-1|
|original|vector|53/60|52/60|-1|
|original|vector_split|56/60|54/60|-2|
|original|vector_rescue|53/60|51/60|-2|
|original|vector_split_rescue|53/60|55/60|+2|
|paraphrase|tfidf|36/60|44/60|+8|
|paraphrase|vector|46/60|46/60|+0|
|paraphrase|vector_split|46/60|51/60|+5|
|paraphrase|vector_rescue|46/60|44/60|-2|
|paraphrase|vector_split_rescue|45/60|50/60|+5|
|human_paraphrase|tfidf|32/60|33/60|+1|
|human_paraphrase|vector|45/60|43/60|-2|
|human_paraphrase|vector_split|46/60|52/60|+6|
|human_paraphrase|vector_rescue|46/60|45/60|-1|
|human_paraphrase|vector_split_rescue|44/60|50/60|+6|

## old / original

|题目|类型|TF-IDF|向量|向量拆分|向量兜底|向量拆分兜底|
|---|---|---|---|---|---|---|
|single-01-battery|单问|1/1|**1/1**|1/1|1/1|1/1|
|single-02-warranty|单问|1/1|1/1|1/1|1/1|1/1|
|single-03-shipping|单问|1/1|1/1|1/1|1/1|1/1|
|single-04-station-dust|单问|1/1|1/1|1/1|1/1|1/1|
|single-05-schedule|单问|1/1|1/1|1/1|1/1|1/1|
|single-06-mopping|单问|1/1|1/1|1/1|1/1|1/1|
|single-07-navigation|单问|1/1|1/1|1/1|1/1|1/1|
|single-08-price-protection|单问|1/1|1/1|1/1|1/1|1/1|
|single-09-voice|单问|**1/1**|**1/1**|**1/1**|**1/1**|**1/1**|
|single-10-noise|单问|1/1|1/1|1/1|1/1|1/1|
|single-11-overview|单问|**1/1**|1/1|1/1|1/1|**1/1**|
|single-12-price|单问|1/1|1/1|1/1|1/1|1/1|
|single-13-promo-1212|单问|**1/1**|1/1|1/1|1/1|1/1|
|single-14-trade-in|单问|**1/1**|1/1|1/1|1/1|1/1|
|single-15-suction|单问|1/1|1/1|1/1|1/1|1/1|
|single-16-brush|单问|1/1|**1/1**|1/1|1/1|**1/1**|
|single-17-carpet|单问|1/1|1/1|1/1|1/1|1/1|
|single-18-size|单问|**0/1**|1/1|1/1|1/1|1/1|
|single-19-station-placement|单问|1/1|1/1|1/1|1/1|1/1|
|single-20-station-water|单问|1/1|1/1|1/1|1/1|1/1|
|single-21-detergent|单问|1/1|1/1|1/1|1/1|1/1|
|single-22-plumbing|单问|1/1|1/1|1/1|1/1|1/1|
|single-23-obstacle|单问|1/1|1/1|1/1|1/1|1/1|
|single-24-threshold|单问|1/1|1/1|1/1|1/1|1/1|
|single-25-pet|单问|1/1|1/1|1/1|1/1|1/1|
|single-26-app-wifi|单问|1/1|1/1|1/1|1/1|1/1|
|single-27-package|单问|1/1|1/1|1/1|1/1|1/1|
|single-28-consumables|单问|**0/1**|1/1|1/1|1/1|1/1|
|single-29-maintenance|单问|1/1|1/1|1/1|1/1|1/1|
|single-30-indicator|单问|1/1|1/1|1/1|1/1|1/1|
|single-31-power|单问|1/1|1/1|1/1|1/1|**1/1**|
|single-32-compare|单问|1/1|1/1|1/1|1/1|1/1|
|single-33-return|单问|1/1|1/1|1/1|1/1|1/1|
|single-34-invoice|单问|1/1|1/1|1/1|1/1|1/1|
|single-35-service|单问|1/1|1/1|1/1|1/1|1/1|
|single-36-child-lock|单问|1/1|1/1|1/1|1/1|1/1|
|single-37-history|单问|1/1|1/1|1/1|1/1|1/1|
|single-38-spot|单问|1/1|1/1|1/1|1/1|1/1|
|single-39-firmware|单问|1/1|1/1|1/1|1/1|1/1|
|single-40-locate|单问|1/1|1/1|1/1|1/1|1/1|
|composite-01-price-overview|复合|**2/2**|**1/2**|**1/2**|**1/2**|**2/2**|
|composite-02-promo-trade-in|复合|2/2|2/2|2/2|2/2|2/2|
|composite-03-protection-return|复合|2/2|2/2|2/2|2/2|2/2|
|composite-04-shipping-warranty|复合|2/2|2/2|**2/2**|2/2|**2/2**|
|composite-05-battery-compare|复合|2/2|**1/2**|2/2|**1/2**|2/2|
|composite-06-suction-noise|复合|2/2|2/2|2/2|**2/2**|2/2|
|composite-07-brush-mopping|复合|2/2|2/2|2/2|**2/2**|2/2|
|composite-08-carpet-threshold|复合|2/2|2/2|2/2|2/2|2/2|
|composite-09-size-placement|复合|2/2|**2/2**|2/2|**2/2**|2/2|
|composite-10-dust-water|复合|2/2|2/2|2/2|2/2|2/2|
|composite-11-detergent-plumbing|复合|2/2|2/2|2/2|2/2|2/2|
|composite-12-navigation-obstacle|复合|2/2|2/2|2/2|2/2|2/2|
|composite-13-pet-app-wifi|复合|2/2|**1/2**|2/2|**1/2**|2/2|
|composite-14-voice-schedule|复合|2/2|2/2|2/2|2/2|2/2|
|composite-15-package-consumables|复合|2/2|2/2|2/2|2/2|2/2|
|composite-16-maintenance-indicator|复合|**2/2**|2/2|**2/2**|2/2|**2/2**|
|composite-17-power-service|复合|2/2|2/2|2/2|2/2|2/2|
|composite-18-child-lock-history|复合|**1/2**|2/2|2/2|2/2|2/2|
|composite-19-spot-firmware|复合|2/2|2/2|2/2|2/2|2/2|
|composite-20-locate-invoice|复合|2/2|2/2|2/2|2/2|2/2|

## old / paraphrase

|题目|类型|TF-IDF|向量|向量拆分|向量兜底|向量拆分兜底|
|---|---|---|---|---|---|---|
|single-01-battery-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-02-warranty-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-03-shipping-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-04-station-dust-machine|单问|1/1|**1/1**|**1/1**|**1/1**|1/1|
|single-05-schedule-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-06-mopping-machine|单问|**1/1**|1/1|1/1|1/1|1/1|
|single-07-navigation-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-08-price-protection-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-09-voice-machine|单问|**1/1**|**1/1**|**1/1**|**1/1**|**1/1**|
|single-10-noise-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-11-overview-machine|单问|1/1|**0/1**|**0/1**|**0/1**|**0/1**|
|single-12-price-machine|单问|1/1|**0/1**|**0/1**|**0/1**|**0/1**|
|single-13-promo-1212-machine|单问|**1/1**|1/1|**1/1**|1/1|1/1|
|single-14-trade-in-machine|单问|**0/1**|1/1|1/1|1/1|1/1|
|single-15-suction-machine|单问|1/1|1/1|1/1|1/1|**1/1**|
|single-16-brush-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-17-carpet-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-18-size-machine|单问|**0/1**|**0/1**|**0/1**|**0/1**|**0/1**|
|single-19-station-placement-machine|单问|**0/1**|1/1|1/1|1/1|1/1|
|single-20-station-water-machine|单问|**0/1**|1/1|1/1|1/1|1/1|
|single-21-detergent-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-22-plumbing-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-23-obstacle-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-24-threshold-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-25-pet-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-26-app-wifi-machine|单问|1/1|1/1|1/1|1/1|**1/1**|
|single-27-package-machine|单问|**0/1**|1/1|1/1|1/1|1/1|
|single-28-consumables-machine|单问|**0/1**|1/1|1/1|1/1|1/1|
|single-29-maintenance-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-30-indicator-machine|单问|**0/1**|1/1|1/1|1/1|1/1|
|single-31-power-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-32-compare-machine|单问|1/1|**0/1**|**0/1**|**0/1**|**0/1**|
|single-33-return-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-34-invoice-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-35-service-machine|单问|**1/1**|**1/1**|**1/1**|**1/1**|**1/1**|
|single-36-child-lock-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-37-history-machine|单问|**0/1**|1/1|1/1|1/1|1/1|
|single-38-spot-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-39-firmware-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-40-locate-machine|单问|1/1|1/1|1/1|1/1|1/1|
|composite-01-price-overview-machine|复合|**1/2**|**0/2**|**1/2**|**1/2**|**1/2**|
|composite-02-promo-trade-in-machine|复合|**1/2**|2/2|2/2|**2/2**|**2/2**|
|composite-03-protection-return-machine|复合|2/2|2/2|2/2|2/2|2/2|
|composite-04-shipping-warranty-machine|复合|**1/2**|2/2|2/2|2/2|2/2|
|composite-05-battery-compare-machine|复合|2/2|**1/2**|**1/2**|**1/2**|**1/2**|
|composite-06-suction-noise-machine|复合|**1/2**|2/2|2/2|2/2|2/2|
|composite-07-brush-mopping-machine|复合|**1/2**|**2/2**|**2/2**|**2/2**|**2/2**|
|composite-08-carpet-threshold-machine|复合|2/2|2/2|2/2|2/2|2/2|
|composite-09-size-placement-machine|复合|**1/2**|2/2|2/2|2/2|2/2|
|composite-10-dust-water-machine|复合|2/2|2/2|2/2|2/2|2/2|
|composite-11-detergent-plumbing-machine|复合|**1/2**|2/2|**2/2**|2/2|**2/2**|
|composite-12-navigation-obstacle-machine|复合|**1/2**|2/2|2/2|2/2|2/2|
|composite-13-pet-app-wifi-machine|复合|2/2|**1/2**|2/2|2/2|2/2|
|composite-14-voice-schedule-machine|复合|2/2|**2/2**|**2/2**|**2/2**|**2/2**|
|composite-15-package-consumables-machine|复合|**0/2**|2/2|2/2|2/2|2/2|
|composite-16-maintenance-indicator-machine|复合|**1/2**|**2/2**|**2/2**|**2/2**|**2/2**|
|composite-17-power-service-machine|复合|2/2|**1/2**|2/2|**1/2**|2/2|
|composite-18-child-lock-history-machine|复合|**1/2**|2/2|2/2|2/2|2/2|
|composite-19-spot-firmware-machine|复合|2/2|2/2|2/2|2/2|2/2|
|composite-20-locate-invoice-machine|复合|**1/2**|2/2|2/2|2/2|2/2|

## old / human_paraphrase

|题目|类型|TF-IDF|向量|向量拆分|向量兜底|向量拆分兜底|
|---|---|---|---|---|---|---|
|single-01-battery-human|单问|1/1|1/1|**1/1**|1/1|1/1|
|single-02-warranty-human|单问|**0/1**|1/1|1/1|1/1|1/1|
|single-03-shipping-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-04-station-dust-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-05-schedule-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-06-mopping-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-07-navigation-human|单问|**0/1**|1/1|1/1|1/1|1/1|
|single-08-price-protection-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-09-voice-human|单问|**1/1**|**1/1**|**1/1**|**1/1**|**1/1**|
|single-10-noise-human|单问|**0/1**|1/1|1/1|1/1|1/1|
|single-11-overview-human|单问|**0/1**|**0/1**|**0/1**|**0/1**|**0/1**|
|single-12-price-human|单问|**0/1**|**0/1**|**0/1**|**0/1**|**0/1**|
|single-13-promo-1212-human|单问|1/1|1/1|1/1|1/1|**1/1**|
|single-14-trade-in-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-15-suction-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-16-brush-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-17-carpet-human|单问|**0/1**|1/1|1/1|1/1|1/1|
|single-18-size-human|单问|**0/1**|1/1|1/1|1/1|1/1|
|single-19-station-placement-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-20-station-water-human|单问|**0/1**|1/1|1/1|1/1|1/1|
|single-21-detergent-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-22-plumbing-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-23-obstacle-human|单问|**0/1**|**0/1**|**0/1**|**0/1**|**0/1**|
|single-24-threshold-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-25-pet-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-26-app-wifi-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-27-package-human|单问|**0/1**|**0/1**|**0/1**|**0/1**|**0/1**|
|single-28-consumables-human|单问|**0/1**|**1/1**|**1/1**|**1/1**|**1/1**|
|single-29-maintenance-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-30-indicator-human|单问|**0/1**|1/1|1/1|1/1|1/1|
|single-31-power-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-32-compare-human|单问|1/1|**0/1**|**0/1**|**0/1**|**0/1**|
|single-33-return-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-34-invoice-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-35-service-human|单问|**1/1**|**1/1**|**1/1**|**1/1**|**1/1**|
|single-36-child-lock-human|单问|**0/1**|1/1|1/1|1/1|1/1|
|single-37-history-human|单问|**0/1**|1/1|1/1|1/1|1/1|
|single-38-spot-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-39-firmware-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-40-locate-human|单问|1/1|1/1|1/1|1/1|1/1|
|composite-01-price-overview-human|复合|**1/2**|**1/2**|**1/2**|**1/2**|**1/2**|
|composite-02-promo-trade-in-human|复合|**1/2**|2/2|2/2|**2/2**|**2/2**|
|composite-03-protection-return-human|复合|2/2|2/2|2/2|2/2|2/2|
|composite-04-shipping-warranty-human|复合|**1/2**|**2/2**|2/2|2/2|**2/2**|
|composite-05-battery-compare-human|复合|2/2|**1/2**|**1/2**|**1/2**|**1/2**|
|composite-06-suction-noise-human|复合|**1/2**|2/2|2/2|2/2|2/2|
|composite-07-brush-mopping-human|复合|**1/2**|2/2|2/2|2/2|2/2|
|composite-08-carpet-threshold-human|复合|2/2|2/2|2/2|2/2|2/2|
|composite-09-size-placement-human|复合|**1/2**|2/2|2/2|2/2|2/2|
|composite-10-dust-water-human|复合|2/2|2/2|2/2|2/2|2/2|
|composite-11-detergent-plumbing-human|复合|**1/2**|2/2|**2/2**|2/2|**2/2**|
|composite-12-navigation-obstacle-human|复合|**1/2**|2/2|2/2|2/2|2/2|
|composite-13-pet-app-wifi-human|复合|2/2|**1/2**|2/2|2/2|2/2|
|composite-14-voice-schedule-human|复合|2/2|**2/2**|**2/2**|**2/2**|**2/2**|
|composite-15-package-consumables-human|复合|**0/2**|2/2|2/2|2/2|2/2|
|composite-16-maintenance-indicator-human|复合|**1/2**|**2/2**|**2/2**|**2/2**|**2/2**|
|composite-17-power-service-human|复合|2/2|**1/2**|2/2|**1/2**|2/2|
|composite-18-child-lock-history-human|复合|**1/2**|2/2|2/2|2/2|2/2|
|composite-19-spot-firmware-human|复合|2/2|2/2|2/2|2/2|2/2|
|composite-20-locate-invoice-human|复合|**1/2**|2/2|2/2|2/2|2/2|

## atomic / original

|题目|类型|TF-IDF|向量|向量拆分|向量兜底|向量拆分兜底|
|---|---|---|---|---|---|---|
|single-01-battery|单问|1/1|1/1|1/1|1/1|1/1|
|single-02-warranty|单问|1/1|1/1|1/1|1/1|1/1|
|single-03-shipping|单问|1/1|1/1|1/1|1/1|1/1|
|single-04-station-dust|单问|1/1|1/1|1/1|1/1|1/1|
|single-05-schedule|单问|1/1|1/1|1/1|1/1|1/1|
|single-06-mopping|单问|1/1|1/1|1/1|1/1|1/1|
|single-07-navigation|单问|1/1|1/1|1/1|1/1|1/1|
|single-08-price-protection|单问|1/1|1/1|1/1|1/1|1/1|
|single-09-voice|单问|**1/1**|**1/1**|**1/1**|**1/1**|**1/1**|
|single-10-noise|单问|1/1|1/1|1/1|1/1|1/1|
|single-11-overview|单问|1/1|1/1|1/1|**1/1**|1/1|
|single-12-price|单问|1/1|1/1|1/1|**1/1**|1/1|
|single-13-promo-1212|单问|1/1|1/1|1/1|1/1|**1/1**|
|single-14-trade-in|单问|1/1|1/1|1/1|1/1|1/1|
|single-15-suction|单问|1/1|1/1|1/1|1/1|1/1|
|single-16-brush|单问|1/1|1/1|1/1|1/1|1/1|
|single-17-carpet|单问|1/1|1/1|1/1|1/1|1/1|
|single-18-size|单问|**0/1**|1/1|1/1|1/1|1/1|
|single-19-station-placement|单问|1/1|1/1|1/1|1/1|1/1|
|single-20-station-water|单问|1/1|1/1|1/1|1/1|1/1|
|single-21-detergent|单问|1/1|1/1|1/1|1/1|1/1|
|single-22-plumbing|单问|1/1|1/1|1/1|1/1|1/1|
|single-23-obstacle|单问|1/1|1/1|1/1|1/1|1/1|
|single-24-threshold|单问|1/1|1/1|1/1|1/1|1/1|
|single-25-pet|单问|1/1|1/1|1/1|1/1|1/1|
|single-26-app-wifi|单问|1/1|1/1|1/1|1/1|1/1|
|single-27-package|单问|1/1|1/1|1/1|1/1|1/1|
|single-28-consumables|单问|**0/1**|1/1|1/1|1/1|1/1|
|single-29-maintenance|单问|1/1|1/1|1/1|1/1|1/1|
|single-30-indicator|单问|1/1|1/1|1/1|1/1|1/1|
|single-31-power|单问|1/1|1/1|1/1|1/1|1/1|
|single-32-compare|单问|1/1|1/1|1/1|1/1|1/1|
|single-33-return|单问|1/1|1/1|**1/1**|1/1|1/1|
|single-34-invoice|单问|1/1|1/1|1/1|1/1|1/1|
|single-35-service|单问|1/1|1/1|1/1|1/1|1/1|
|single-36-child-lock|单问|1/1|1/1|1/1|1/1|1/1|
|single-37-history|单问|1/1|1/1|1/1|1/1|1/1|
|single-38-spot|单问|1/1|1/1|1/1|1/1|1/1|
|single-39-firmware|单问|1/1|1/1|1/1|1/1|1/1|
|single-40-locate|单问|1/1|1/1|1/1|1/1|1/1|
|composite-01-price-overview|复合|**2/2**|**1/2**|**2/2**|**1/2**|**2/2**|
|composite-02-promo-trade-in|复合|2/2|**2/2**|**2/2**|**2/2**|**2/2**|
|composite-03-protection-return|复合|2/2|2/2|2/2|2/2|2/2|
|composite-04-shipping-warranty|复合|**1/2**|2/2|2/2|2/2|2/2|
|composite-05-battery-compare|复合|2/2|2/2|2/2|2/2|2/2|
|composite-06-suction-noise|复合|2/2|2/2|2/2|2/2|2/2|
|composite-07-brush-mopping|复合|2/2|2/2|2/2|2/2|2/2|
|composite-08-carpet-threshold|复合|**2/2**|**2/2**|2/2|**2/2**|2/2|
|composite-09-size-placement|复合|**1/2**|**2/2**|2/2|**2/2**|2/2|
|composite-10-dust-water|复合|**1/2**|**1/2**|**1/2**|**1/2**|**1/2**|
|composite-11-detergent-plumbing|复合|2/2|2/2|2/2|2/2|2/2|
|composite-12-navigation-obstacle|复合|2/2|2/2|2/2|2/2|2/2|
|composite-13-pet-app-wifi|复合|2/2|2/2|2/2|2/2|2/2|
|composite-14-voice-schedule|复合|2/2|**2/2**|**2/2**|2/2|2/2|
|composite-15-package-consumables|复合|**1/2**|2/2|2/2|2/2|2/2|
|composite-16-maintenance-indicator|复合|**1/2**|**2/2**|2/2|**2/2**|2/2|
|composite-17-power-service|复合|2/2|2/2|2/2|2/2|2/2|
|composite-18-child-lock-history|复合|2/2|2/2|2/2|2/2|2/2|
|composite-19-spot-firmware|复合|2/2|2/2|2/2|2/2|2/2|
|composite-20-locate-invoice|复合|2/2|2/2|2/2|2/2|2/2|

## atomic / paraphrase

|题目|类型|TF-IDF|向量|向量拆分|向量兜底|向量拆分兜底|
|---|---|---|---|---|---|---|
|single-01-battery-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-02-warranty-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-03-shipping-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-04-station-dust-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-05-schedule-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-06-mopping-machine|单问|1/1|**1/1**|**1/1**|**1/1**|**1/1**|
|single-07-navigation-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-08-price-protection-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-09-voice-machine|单问|**1/1**|**1/1**|**1/1**|**1/1**|**1/1**|
|single-10-noise-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-11-overview-machine|单问|**1/1**|1/1|**1/1**|**1/1**|**1/1**|
|single-12-price-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-13-promo-1212-machine|单问|1/1|1/1|**1/1**|1/1|1/1|
|single-14-trade-in-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-15-suction-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-16-brush-machine|单问|1/1|1/1|1/1|1/1|**1/1**|
|single-17-carpet-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-18-size-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-19-station-placement-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-20-station-water-machine|单问|**1/1**|1/1|1/1|1/1|**1/1**|
|single-21-detergent-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-22-plumbing-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-23-obstacle-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-24-threshold-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-25-pet-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-26-app-wifi-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-27-package-machine|单问|1/1|1/1|1/1|**1/1**|1/1|
|single-28-consumables-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-29-maintenance-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-30-indicator-machine|单问|**1/1**|1/1|1/1|1/1|1/1|
|single-31-power-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-32-compare-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-33-return-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-34-invoice-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-35-service-machine|单问|**1/1**|**1/1**|**1/1**|**1/1**|**1/1**|
|single-36-child-lock-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-37-history-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-38-spot-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-39-firmware-machine|单问|1/1|1/1|1/1|1/1|1/1|
|single-40-locate-machine|单问|1/1|1/1|1/1|1/1|1/1|
|composite-01-price-overview-machine|复合|**1/2**|**2/2**|**2/2**|**2/2**|**2/2**|
|composite-02-promo-trade-in-machine|复合|2/2|**2/2**|**2/2**|**2/2**|**2/2**|
|composite-03-protection-return-machine|复合|**1/2**|2/2|2/2|2/2|2/2|
|composite-04-shipping-warranty-machine|复合|**1/2**|2/2|2/2|2/2|2/2|
|composite-05-battery-compare-machine|复合|**1/2**|2/2|2/2|2/2|2/2|
|composite-06-suction-noise-machine|复合|2/2|2/2|2/2|2/2|2/2|
|composite-07-brush-mopping-machine|复合|**1/2**|**2/2**|**2/2**|**2/2**|**2/2**|
|composite-08-carpet-threshold-machine|复合|2/2|2/2|2/2|2/2|2/2|
|composite-09-size-placement-machine|复合|**1/2**|**1/2**|2/2|**1/2**|2/2|
|composite-10-dust-water-machine|复合|2/2|**1/2**|2/2|**1/2**|2/2|
|composite-11-detergent-plumbing-machine|复合|2/2|2/2|2/2|2/2|2/2|
|composite-12-navigation-obstacle-machine|复合|**2/2**|2/2|2/2|2/2|2/2|
|composite-13-pet-app-wifi-machine|复合|2/2|**1/2**|2/2|**1/2**|2/2|
|composite-14-voice-schedule-machine|复合|**2/2**|**2/2**|**2/2**|**2/2**|**2/2**|
|composite-15-package-consumables-machine|复合|**1/2**|2/2|2/2|2/2|2/2|
|composite-16-maintenance-indicator-machine|复合|**2/2**|**2/2**|2/2|**2/2**|2/2|
|composite-17-power-service-machine|复合|2/2|**1/2**|2/2|**1/2**|2/2|
|composite-18-child-lock-history-machine|复合|**1/2**|**2/2**|2/2|**2/2**|2/2|
|composite-19-spot-firmware-machine|复合|2/2|**1/2**|2/2|**1/2**|2/2|
|composite-20-locate-invoice-machine|复合|2/2|2/2|2/2|2/2|2/2|

## atomic / human_paraphrase

|题目|类型|TF-IDF|向量|向量拆分|向量兜底|向量拆分兜底|
|---|---|---|---|---|---|---|
|single-01-battery-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-02-warranty-human|单问|**1/1**|1/1|1/1|1/1|1/1|
|single-03-shipping-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-04-station-dust-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-05-schedule-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-06-mopping-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-07-navigation-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-08-price-protection-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-09-voice-human|单问|**1/1**|**1/1**|**1/1**|**1/1**|**1/1**|
|single-10-noise-human|单问|**0/1**|1/1|1/1|1/1|1/1|
|single-11-overview-human|单问|**0/1**|**0/1**|**0/1**|**0/1**|**0/1**|
|single-12-price-human|单问|**0/1**|**0/1**|**0/1**|**0/1**|**0/1**|
|single-13-promo-1212-human|单问|**1/1**|1/1|1/1|1/1|**1/1**|
|single-14-trade-in-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-15-suction-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-16-brush-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-17-carpet-human|单问|**0/1**|1/1|1/1|1/1|1/1|
|single-18-size-human|单问|**0/1**|1/1|1/1|1/1|1/1|
|single-19-station-placement-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-20-station-water-human|单问|**1/1**|**1/1**|**1/1**|**1/1**|**1/1**|
|single-21-detergent-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-22-plumbing-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-23-obstacle-human|单问|**0/1**|1/1|1/1|1/1|1/1|
|single-24-threshold-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-25-pet-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-26-app-wifi-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-27-package-human|单问|**0/1**|1/1|1/1|1/1|1/1|
|single-28-consumables-human|单问|**0/1**|1/1|1/1|1/1|1/1|
|single-29-maintenance-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-30-indicator-human|单问|**1/1**|1/1|1/1|1/1|1/1|
|single-31-power-human|单问|**1/1**|1/1|1/1|1/1|1/1|
|single-32-compare-human|单问|**0/1**|1/1|1/1|1/1|1/1|
|single-33-return-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-34-invoice-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-35-service-human|单问|1/1|**1/1**|**1/1**|**1/1**|**1/1**|
|single-36-child-lock-human|单问|**0/1**|1/1|1/1|1/1|1/1|
|single-37-history-human|单问|**0/1**|1/1|1/1|1/1|1/1|
|single-38-spot-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-39-firmware-human|单问|1/1|1/1|1/1|1/1|1/1|
|single-40-locate-human|单问|1/1|1/1|1/1|1/1|1/1|
|composite-01-price-overview-human|复合|**1/2**|**2/2**|**2/2**|**2/2**|**2/2**|
|composite-02-promo-trade-in-human|复合|2/2|**2/2**|**2/2**|**2/2**|**2/2**|
|composite-03-protection-return-human|复合|**1/2**|2/2|2/2|2/2|2/2|
|composite-04-shipping-warranty-human|复合|**1/2**|2/2|2/2|2/2|**2/2**|
|composite-05-battery-compare-human|复合|**2/2**|2/2|2/2|2/2|2/2|
|composite-06-suction-noise-human|复合|2/2|2/2|2/2|2/2|2/2|
|composite-07-brush-mopping-human|复合|**1/2**|**2/2**|2/2|2/2|2/2|
|composite-08-carpet-threshold-human|复合|2/2|2/2|2/2|2/2|2/2|
|composite-09-size-placement-human|复合|**1/2**|**1/2**|2/2|**1/2**|2/2|
|composite-10-dust-water-human|复合|2/2|**1/2**|2/2|**1/2**|2/2|
|composite-11-detergent-plumbing-human|复合|2/2|2/2|2/2|2/2|2/2|
|composite-12-navigation-obstacle-human|复合|2/2|2/2|2/2|2/2|2/2|
|composite-13-pet-app-wifi-human|复合|2/2|**1/2**|2/2|**1/2**|2/2|
|composite-14-voice-schedule-human|复合|**2/2**|**2/2**|**2/2**|**2/2**|**2/2**|
|composite-15-package-consumables-human|复合|**1/2**|2/2|2/2|2/2|2/2|
|composite-16-maintenance-indicator-human|复合|**2/2**|**2/2**|2/2|**2/2**|2/2|
|composite-17-power-service-human|复合|2/2|**1/2**|2/2|**1/2**|2/2|
|composite-18-child-lock-history-human|复合|**1/2**|**2/2**|2/2|**2/2**|2/2|
|composite-19-spot-firmware-human|复合|2/2|**1/2**|2/2|**1/2**|2/2|
|composite-20-locate-invoice-human|复合|2/2|**2/2**|2/2|2/2|2/2|

## 说明

事件链只统计 `asr.final → retrieval.result → rag.injected → answer.audio`。回答音频由独立 Qwen3-ASR 再次转录，文本全事实和音频全事实均按题目文件中的全部目标事实判断。

每题只执行一次，以避免 30 个矩阵单元重复两轮造成数千次生成。问题音频对同一问题组固定，MiniCPM 每轮重新加载 AUDIO 输入并重置会话。
