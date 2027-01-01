**Volume 21. Sequence Model**

# 05. Time Series Modeling

## 05.00 Time Series Overview

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

시계열 모델링(Time Series Modeling)은 시간에 따라 변화하는 데이터를 이해하고 표현하며 예측하는 인공지능(Artificial Intelligence)과 통계적 학습(Statistical Learning)의 핵심 분야이다. 개별 관측값을 독립적인 표본으로 취급하는 경우가 많은 전통적인 기계학습(Machine Learning) 문제와 달리, 시계열 문제는 과거 관측값(Past Observations), 현재 상태(Present Conditions), 미래 결과(Future Outcomes)를 연결하는 시간적 의존성(Temporal Dependency)을 포함한다.

시계열(Time Series)은 시간 순서에 따라 기록된 관측값의 집합으로, 일반적으로 규칙적이거나 불규칙한 시간 간격으로 구성된다. 대표적인 사례로는 온도 측정값(Temperature Measurements), 금융 거래(Financial Transactions), 산업용 센서 측정값(Industrial Sensor Readings), 전력 소비량(Electricity Consumption), 네트워크 트래픽(Network Traffic), 로봇 원격 측정 데이터(Robotic Telemetry) 등이 있다. 각각의 관측값은 단순한 측정값뿐만 아니라 기반 시스템의 변화하는 동작에 관한 정보도 나타낸다.

시계열 데이터(Time Series Data)의 가장 중요한 특징은 시간적 의존성(Temporal Dependency)이다. 시스템의 현재 상태는 이전 상태, 축적된 과거 정보(Historical Information), 외부 환경 조건(External Environmental Conditions)에 의존할 수 있다. 따라서 관측값을 무작위로 재배열하면 의미 있는 관계가 손실될 수 있다. 시계열 모델링은 시간 순서(Chronological Order)를 유지하고 서로 다른 시간적 규모(Temporal Scale)에 걸쳐 존재하는 의존성을 명시적으로 고려해야 한다.

시계열 데이터는 단변량 시계열(Univariate Time Series)과 다변량 시계열(Multivariate Time Series)로 구분할 수 있다. 단변량 시계열은 시간별 온도나 일별 전력 소비량과 같이 하나의 관측 변수(Observed Variable)를 포함한다. 다변량 시계열은 산업용 기계의 모터 온도(Motor Temperature), 회전 속도(Rotational Speed), 진동(Vibration), 전류(Electrical Current), 기계적 부하(Mechanical Load)와 같이 시간에 따라 관측되는 여러 변수를 포함한다.

시계열 데이터의 통계적 특성(Statistical Properties)을 이해하는 것은 적절한 모델링 전략(Modeling Strategy)을 선택하는 데 필수적이다. 주요 특성에는 정상성(Stationarity), 자기상관(Autocorrelation), 추세(Trend), 계절성(Seasonality), 순환적 행동(Cyclic Behavior), 무작위 변동(Random Fluctuation) 등이 포함된다. 이러한 특성은 과거의 패턴이 안정적으로 유지되는지, 이전 측정값을 기반으로 미래 관측값을 신뢰성 있게 추정할 수 있는지에 관한 정보를 제공한다.

정상성(Stationarity)은 시계열의 특정 통계적 특성이 시간에 따라 일정하게 유지되는 조건을 의미한다. 약한 정상 과정(Weakly Stationary Process)에서는 평균(Mean)과 분산(Variance)이 일정하게 유지되며, 공분산(Covariance)은 관측값의 절대적인 시간 위치가 아니라 관측값 사이의 시간적 거리(Temporal Distance)에 의존한다. 많은 고전적 통계 모델(Classical Statistical Models)은 수학적으로 다루기 쉬운 관계를 설정하기 위해 정상성 가정(Stationarity Assumption)에 의존한다.

추세(Trend)는 시계열의 장기적인 방향성 변화를 나타내며, 계절성(Seasonality)은 비교적 일정한 주기에 따라 반복되는 패턴을 의미한다. 전력 소비량은 일간 및 주간 계절성을 나타낼 수 있으며, 장비 열화(Equipment Degradation)는 진동 측정값에서 점진적인 상승 추세(Upward Trend)를 발생시킬 수 있다. 이러한 구성 요소를 식별하면 예측 가능한 행동(Predictable Behavior)과 예상하지 못한 변화(Unexpected Changes)를 구분하는 데 도움이 된다.

고전적 시계열 모델(Classical Time Series Models)은 시간적 분석(Temporal Analysis)을 위한 중요한 수학적 기반을 제공한다. 자기회귀 모델(Autoregressive Model, AR)은 이전 관측값의 가중 결합(Weighted Combination)을 사용하여 현재 관측값을 추정한다. 이동평균 모델(Moving Average Model, MA)은 과거의 무작위 혁신항(Random Innovations) 또는 예측 오차(Forecast Errors)를 통해 현재 값을 표현한다. 이러한 접근법은 시간적 의존성을 설명하기 위한 비교적 단순하고 해석 가능한 메커니즘을 제공한다.

자기회귀 누적 이동평균 모델(Autoregressive Integrated Moving Average, ARIMA)은 자기회귀(Autoregression), 차분(Differencing), 이동평균(Moving Average) 구성 요소를 결합한다. 차분은 특정 비정상 시계열(Nonstationary Time Series)을 정상 표현(Stationary Representation)으로 변환하는 데 도움이 된다. ARIMA는 시간적 관계가 주로 선형적이고 충분한 과거 관측값을 확보할 수 있는 경우에 특히 유용한 예측 기준 모델(Forecasting Baseline)로 활용된다.

칼만 필터링(Kalman Filtering)은 재귀적 상태 추정(Recursive State Estimation)을 기반으로 하는 상호 보완적인 접근법을 제공한다. 칼만 필터(Kalman Filter)는 직접 관측된 측정값에만 의존하는 대신, 동적 모델(Dynamic Model)의 예측값과 새롭게 입력되는 관측값을 결합하여 기반 시스템의 상태를 추정한다. 이러한 접근법은 측정 불확실성(Measurement Uncertainty)이 존재하는 로봇공학(Robotics), 항법(Navigation), 센서 융합(Sensor Fusion), 산업 모니터링(Industrial Monitoring)에서 특히 중요하다.

딥러닝 접근법(Deep Learning Approaches)은 시계열 모델링을 많은 고전적 통계 방법의 가정 이상으로 확장한다. 순환 신경망(Recurrent Neural Network, RNN)은 관측값을 순차적으로 처리하고 과거 정보에 대한 은닉 표현(Hidden Representation)을 유지한다. 시간 단계(Time Step)에 걸쳐 적용되는 비선형 변환(Nonlinear Transformation)과 공유 매개변수(Shared Parameters)를 통해 복잡한 시간적 관계를 학습 데이터(Training Data)로부터 직접 학습할 수 있다.

장단기 기억 신경망(Long Short-Term Memory, LSTM)은 정보의 유지, 수정 및 전달을 제어하는 특수한 게이트 메커니즘(Gating Mechanism)을 통해 순환 모델링(Recurrent Modeling)을 개선한다. 이러한 메커니즘은 기울기 소실 문제(Vanishing Gradient Problem)를 완화하고 더 긴 시간 간격에 걸친 학습을 지원한다. LSTM은 수요 예측(Demand Forecasting), 장비 상태 모니터링(Equipment Condition Monitoring), 다변량 센서 분석(Multivariate Sensor Analysis)에 폭넓게 적용할 수 있다.

시퀀스-투-시퀀스 구조(Sequence-to-Sequence Architecture, Seq2Seq)는 과거 입력 시퀀스로부터 여러 미래 관측값을 예측하기 위한 유연한 프레임워크(Framework)를 제공한다. 인코더(Encoder)는 사용 가능한 관측 윈도우(Observation Window)를 처리하고, 디코더(Decoder)는 이에 대응하는 예측 시퀀스(Prediction Sequence)를 생성한다. 이러한 구조는 예측 범위(Forecast Horizon)의 길이가 과거 입력 시퀀스(Historical Input Sequence)의 길이와 다른 경우에 특히 유용하다.

하이브리드 모델(Hybrid Model)은 통계적 방법(Statistical Methods)과 딥러닝 구조(Deep Learning Architecture)를 결합하여 상호 보완적인 장점을 활용한다. 통계 모델(Statistical Model)은 선형 추세(Linear Trend)와 반복적인 계절성 패턴(Seasonal Pattern)을 포착하고, 신경망(Neural Network)은 비선형 관계(Nonlinear Relationship) 또는 잔차 행동(Residual Behavior)을 학습할 수 있다. 하이브리드 모델링은 유연성을 향상시킬 수 있지만, 그 효과는 더 단순한 대안 모델과의 체계적인 평가(Systematic Evaluation)를 통해 검증되어야 한다.

특징 공학(Feature Engineering)은 시계열 모델링의 필수적인 구성 요소이다. 시차 특징(Lag Features)은 이전 시간 단계의 관측값을 표현하여 모델이 과거 상태에 명시적으로 접근할 수 있도록 한다. 이동 통계량(Rolling Statistics)은 이동평균(Moving Average), 표준편차(Standard Deviation), 최솟값(Minimum Value), 최댓값(Maximum Value)을 통해 최근 행동을 요약한다. 외부 변수(External Variables)는 관측 대상 시스템에 영향을 미치는 요인에 대한 추가적인 맥락 정보를 제공한다.

이상 탐지(Anomaly Detection)는 시계열 모델링의 범위를 미래 예측(Future Prediction)에서 비정상적인 시간적 행동(Abnormal Temporal Behavior)의 식별로 확장한다. 통계적 임계값(Statistical Threshold), LSTM 오토인코더(LSTM Autoencoder), 예측 오차 기반 방법(Forecast Error Methods)은 비정상적인 관측값이나 시퀀스를 탐지하기 위한 서로 다른 메커니즘을 제공한다. 신뢰성 있는 이상 탐지를 위해서는 실제 운영 이상(Operational Anomaly)을 측정 잡음(Measurement Noise), 계절적 변동(Seasonal Variation), 정상적인 시스템 행동 변화와 구분해야 한다.

평가(Evaluation)에서는 예측 정확도(Predictive Accuracy)와 시간적 일관성(Temporal Consistency)을 모두 신중하게 고려해야 한다. 평균 절대 오차(Mean Absolute Error, MAE), 평균 제곱 오차(Mean Squared Error, MSE), 평균 제곱근 오차(Root Mean Squared Error, RMSE)는 예측값과 관측값 사이의 차이를 정량화한다. 평균 절대 백분율 오차(Mean Absolute Percentage Error, MAPE)는 상대적인 예측 오차를 표현하지만 실제 값이 0에 가까워질 경우 문제가 발생한다. 예측 특화 평가지표(Forecasting-Specific Metrics)는 모델의 비교 성능에 대한 추가적인 관점을 제공한다.

학습(Training), 검증(Validation), 테스트(Testing) 절차는 데이터셋(Dataset)의 시간적 구조(Temporal Structure)를 유지해야 한다. 시계열 관측값을 무작위로 분할하면 미래 정보가 학습 과정에서 사용되어 데이터 누출(Data Leakage)이 발생할 수 있다. 시간 순서 기반 분할(Chronological Splitting)과 순차 전진 검증(Walk-Forward Validation)은 해당 예측 시점에 실제로 사용 가능한 정보만으로 예측을 생성하도록 보장함으로써 더욱 현실적인 평가 조건(Evaluation Conditions)을 제공한다.

산업적 응용(Industrial Applications)은 시계열 모델링의 실질적인 중요성을 보여준다. 금융 시스템(Financial Systems)은 과거 시장 행동과 거래 패턴을 분석하며, 스마트 시티 플랫폼(Smart City Platform)은 교통 혼잡(Traffic Congestion), 에너지 수요(Energy Demand), 환경 조건(Environmental Conditions)을 예측한다. 예지 보전 시스템(Predictive Maintenance System)은 장비 열화를 모니터링하며, 로봇 플랫폼(Robotic Platform)은 원격 측정 데이터를 분석하여 운영 상태(Operational State)를 추정하고 잠재적인 고장(Potential Failure)을 예측한다.

피지컬 AI 시스템(Physical AI System)에서 시계열 모델링은 과거의 인식 정보(Historical Perception)를 변화하는 물리적 조건(Physical Conditions) 및 미래 운영 의사결정(Operational Decision-Making)과 연결한다. 센서 측정값(Sensor Measurements), 액추에이터 명령(Actuator Commands), 운동 궤적(Motion Trajectories), 환경 관측값(Environmental Observations)은 동적인 상호작용(Dynamic Interaction)을 종합적으로 표현한다. 효과적인 시간적 모델링(Temporal Modeling)은 자율 시스템(Autonomous System)의 상태 추정(State Estimation), 예지 보전(Predictive Maintenance), 운동 예측(Motion Forecasting), 적응형 의사결정(Adaptive Decision-Making)을 지원한다.

궁극적으로 시계열 모델링(Time Series Modeling)은 시간 순서에 따른 관측값을 실행 가능한 지능(Actionable Intelligence)으로 변환하기 위한 기반을 확립한다. 고전적 통계 모델(Classical Statistical Models)은 해석 가능성(Interpretability)과 수학적 구조(Mathematical Structure)를 제공하며, 딥러닝 접근법(Deep Learning Approaches)은 복잡한 시간적 의존성을 처리하기 위한 더욱 높은 유연성(Flexibility)을 제공한다. 이러한 접근법을 실질적으로 통합하기 위해서는 신뢰성 있는 데이터 준비(Data Preparation), 적절한 특징 공학(Feature Engineering), 엄격한 평가(Rigorous Evaluation), 실제 운영 조건(Real-World Operating Conditions)에 대한 지속적인 고려가 필요하다.

## 05.01 Classical Models

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

고전적 시계열 모델(Classical Time Series Models)은 시간에 따라 변화하는 관측값을 분석하기 위한 수학적 및 통계적 기반을 제공한다. 주로 입력 특징(Input Features)과 목표 변수(Target Variables) 사이의 관계를 학습하는 일반적인 기계학습 접근법(Machine Learning Approaches)과 달리, 고전적 시계열 모델은 구조화된 수학적 관계를 통해 시간적 의존성(Temporal Dependency), 과거 관측값(Historical Observations), 무작위 교란(Random Disturbances), 기반 시스템 동역학(Underlying System Dynamics)을 명시적으로 표현한다.

고전적 시계열 모델링(Classical Time Series Modeling)의 근본적인 목적은 이전 관측값과 과거 교란이 현재 및 미래 행동에 어떠한 영향을 미치는지 설명하는 것이다. 자기회귀 모델(Autoregressive Model), 이동평균 모델(Moving Average Model), 자기회귀 누적 이동평균 모델(Autoregressive Integrated Moving Average Model), 칼만 필터(Kalman Filter)는 이러한 목적을 달성하기 위한 서로 다른 접근법을 나타낸다. 각각의 방법은 시간적 구조(Temporal Structure), 불확실성(Uncertainty), 관측 변수 또는 은닉 변수(Hidden Variables)의 변화에 관한 특정 가정을 도입한다.

일반적으로 AR로 약칭되는 자기회귀 모델(Autoregressive Model)은 시계열의 현재 값을 이전 관측값들의 가중 결합(Weighted Combination)과 무작위 교란(Random Disturbance)으로 표현한다. AR(p)로 표기되는 p차 자기회귀 모델(Autoregressive Model of Order p)은 이전 p개의 관측값을 예측 과정에 포함한다. 이러한 관측값에 대응하는 계수(Coefficients)는 현재 값에 미치는 영향의 크기(Magnitude)와 방향(Direction)을 결정한다.

자기회귀 메커니즘(Autoregressive Mechanism)은 과거 관측값이 미래 행동에 관한 의미 있는 정보를 포함한다고 가정한다. 예를 들어 산업용 모터(Industrial Motor)의 현재 온도는 이전 측정 구간의 온도에 크게 의존할 수 있다. 과거 데이터(Historical Data)로부터 자기회귀 계수(Autoregressive Coefficients)를 추정함으로써 모델은 지속적인 시간적 관계(Temporal Relationships)를 포착하고, 기반 시스템에 대한 명시적인 물리적 설명(Physical Description) 없이도 예측값을 생성할 수 있다.

정상성(Stationarity)은 자기회귀 모델을 구축할 때 고려해야 하는 중요한 요소이다. 정상 자기회귀 과정(Stationary Autoregressive Process)은 시간에 따라 안정적인 통계적 특성(Statistical Properties)을 유지하므로 추정된 계수가 일관된 시간적 관계를 표현할 수 있다. 시계열이 상당한 추세(Trend) 또는 구조적 변화(Structural Change)를 나타내는 경우에는 자기회귀 모델을 효과적으로 적용하기 전에 추세 제거(Detrending)나 차분(Differencing)과 같은 변환이 필요할 수 있다.

자기회귀 차수(Autoregressive Order)의 선택은 모델에 얼마나 많은 과거 정보(Historical Information)를 포함할 것인지를 결정한다. 지나치게 작은 차수는 중요한 시간적 의존성을 포착하지 못할 수 있으며, 불필요하게 큰 차수는 추정 불확실성(Estimation Uncertainty)과 과적합(Overfitting)을 증가시킬 수 있다. 편자기상관함수(Partial Autocorrelation Function, PACF), 아카이케 정보 기준(Akaike Information Criterion, AIC), 베이지안 정보 기준(Bayesian Information Criterion, BIC)은 적절한 모델 차수를 식별하기 위한 유용한 메커니즘을 제공한다.

일반적으로 MA로 약칭되는 이동평균 모델(Moving Average Model)은 현재 관측값을 과정의 평균(Process Mean), 현재의 무작위 혁신항(Random Innovation), 과거의 무작위 혁신항의 결합으로 설명한다. MA(q)로 표기되는 q차 이동평균 모델(Moving Average Model of Order q)은 이전 q개의 혁신항을 포함한다. 자기회귀 모델과 달리 이동평균 모델은 과거 관측값 자체가 아니라 과거 교란(Historical Disturbances)의 영향을 명시적으로 표현한다.

통계적 이동평균 모델(Statistical Moving Average Model)은 데이터 평활화(Data Smoothing)와 특징 공학(Feature Engineering)에 일반적으로 사용되는 이동평균(Rolling Moving Average)과 혼동해서는 안 된다. 이동평균은 사전에 정의된 윈도우(Window) 내에 포함된 관측값의 산술평균(Arithmetic Mean)을 계산한다. 반면 MA 모델은 관측되지 않은 무작위 혁신항이 확률 과정(Stochastic Process)을 통해 어떻게 전파되고, 제한된 수의 후속 시간 단계(Time Steps)에 걸쳐 관측값에 어떠한 영향을 미치는지를 설명한다.

이동평균 모델은 예상하지 못한 교란(Unexpected Disturbances)이 일시적인 영향을 발생시키는 경우에 특히 유용하다. 예를 들어 산업용 기계에 갑작스러운 기계적 부하(Mechanical Load)가 가해지면 진동 측정값(Vibration Measurements)에 단기적인 편차(Short-Lived Deviation)가 발생할 수 있다. 기반 과정(Underlying Process)이 가정된 모델 구조(Model Structure)와 합리적으로 일치한다면 MA 모델은 이러한 교란이 후속 관측값에 미치는 통계적 영향(Statistical Influence)을 표현할 수 있다.

자기상관함수(Autocorrelation Function, ACF)는 이동평균 과정(Moving Average Process)을 식별하기 위한 유용한 정보를 제공한다. 이론적인 MA(q) 과정에서는 시차(Lag) q 이후의 자기상관(Autocorrelation)이 0이 되는 반면, 편자기상관함수(Partial Autocorrelation Function)는 일반적으로 점진적인 감소 또는 진동 감쇠(Oscillatory Decay)를 나타낸다. 실제 데이터셋에서는 표본 변동성(Sampling Variability)과 측정 잡음(Measurement Noise)으로 인해 완벽하게 정의된 패턴을 관찰하기 어려우므로 통계적 진단(Statistical Diagnostics)과 경험적 모델 비교(Empirical Model Comparison)가 필요하다.

자기회귀 구성 요소(Autoregressive Component)와 이동평균 구성 요소(Moving Average Component)는 일반적으로 ARMA로 알려진 자기회귀 이동평균 모델(Autoregressive Moving Average Model)로 결합할 수 있다. ARMA(p, q) 모델은 이전 관측값의 영향과 과거 무작위 혁신항의 영향을 모두 표현한다. 이러한 결합 구조(Combined Structure)는 자기회귀 또는 이동평균 구성 요소만으로 효율적으로 표현하기 어려운 정상 확률 과정(Stationary Stochastic Process)을 설명하기 위한 더욱 높은 유연성을 제공한다.

일반적으로 ARIMA로 약칭되는 자기회귀 누적 이동평균 모델(Autoregressive Integrated Moving Average Model)은 특정 형태의 비정상성(Nonstationarity)을 처리하기 위해 차분(Differencing)을 도입하여 ARMA 모델링을 확장한다. ARIMA 모델은 p, d, q라는 세 가지 매개변수(Parameters)로 표현된다. 이러한 매개변수는 각각 자기회귀 차수(Autoregressive Order), 차분 차수(Differencing Order), 이동평균 차수(Moving Average Order)를 지정하며, 변환된 과정의 시간적 구조(Temporal Structure)를 정의한다.

차분(Differencing)은 연속된 관측값 사이의 차이를 계산하여 시계열을 변환한다. 1차 차분(First-Order Differencing)은 특정 확률적 추세(Stochastic Trend)를 제거할 수 있으며, 2차 차분(Second-Order Differencing)은 더욱 복잡한 형태의 비정상성을 처리하는 데 적합할 수 있다. 그러나 과도한 차분(Excessive Differencing)은 잡음을 증폭시키고 불필요한 시간적 의존성을 도입하며 예측 성능(Forecasting Performance)을 저하시킬 수 있다. 따라서 차분 차수는 신중하게 선택해야 한다.

ARIMA 모델 개발(ARIMA Model Development)은 일반적으로 탐색적 시계열 분석(Exploratory Time Series Analysis)에서 시작된다. 과거 관측값을 분석하여 추세(Trend), 계절적 패턴(Seasonal Patterns), 구조적 변화(Structural Changes), 잠재적 이상 현상(Potential Abnormalities)을 식별한다. 확장 디키-풀러 검정(Augmented Dickey-Fuller Test, ADF Test)과 같은 통계적 검정(Statistical Tests)은 단위근 비정상성(Unit-Root Nonstationarity)에 관한 근거를 제공하며, 자기상관 및 편자기상관 분석은 후보 자기회귀 차수와 이동평균 차수를 식별하는 데 도움이 된다.

후보 ARIMA 구성(Candidate ARIMA Configurations)을 선택한 이후에는 일반적으로 최대우도추정(Maximum Likelihood Estimation, MLE)을 포함하는 통계적 최적화 방법(Statistical Optimization Methods)을 사용하여 모델 매개변수를 추정한다. 이후 잔차 진단(Residual Diagnostics)을 수행하여 설명되지 않은 의미 있는 시간적 의존성이 남아 있는지를 확인한다. 잔차 자기상관(Residual Autocorrelation)은 부적절한 모델 구조를 나타낼 수 있으며, 근사적으로 상관관계가 없는 잔차(Uncorrelated Residuals)는 중요한 선형 시간적 관계가 포착되었다는 근거를 제공한다.

ARIMA 예측(ARIMA Forecasting)은 학습된 자기회귀 및 이동평균 관계를 후속 시간 단계에 걸쳐 전파하고, 필요한 경우 차분 변환을 역변환함으로써 미래 추정값(Future Estimates)을 생성한다. 가정된 통계 모델(Statistical Model)에서 발생하는 예측 불확실성(Forecasting Uncertainty)을 표현하기 위해 예측 구간(Prediction Interval)을 계산할 수도 있다. 누적 과정(Integrated Process)의 경우 이러한 예측 구간은 일반적으로 예측 범위(Forecast Horizon)가 증가함에 따라 더욱 넓어진다.

실용적인 ARIMA 구현(ARIMA Implementation)은 파이썬(Python)의 Statsmodels와 같은 통계 계산 라이브러리(Statistical Computing Library)를 사용하여 개발할 수 있다. 일반적인 구현 과정에는 시간 순서 기반 데이터셋 분할(Chronological Dataset Partitioning), 모델 구성(Model Configuration), 매개변수 추정(Parameter Estimation), 잔차 분석(Residual Analysis), 예측 평가(Forecasting Evaluation)가 포함된다. 자동 차수 선택(Automated Order Selection)은 실험을 가속화할 수 있지만, 최종 구성은 학습에 사용되지 않은 관측값과 더욱 단순한 예측 기준 모델(Forecasting Baselines)을 통해 검증해야 한다.

일반적으로 SARIMA로 알려진 계절성 자기회귀 누적 이동평균 모델(Seasonal Autoregressive Integrated Moving Average Model)은 계절성 자기회귀(Seasonal Autoregression), 계절성 차분(Seasonal Differencing), 계절성 이동평균(Seasonal Moving Average) 구성 요소를 도입하여 기존 ARIMA 프레임워크를 확장한다. 이러한 확장은 반복적인 시간적 패턴을 나타내는 전력 수요(Electricity Demand), 교통 활동(Transportation Activity), 산업 생산(Industrial Production) 데이터에 유용하다. 외부 회귀 변수(External Regressors)를 포함하는 모델은 관련 환경 변수나 운영 변수도 추가로 고려할 수 있다.

칼만 필터(Kalman Filter)는 재귀적 상태 추정(Recursive State Estimation)을 기반으로 하는 고전적 시계열 모델링의 또 다른 범주를 나타낸다. 칼만 필터는 관측값 사이의 관계만을 직접 모델링하는 대신, 동적 시스템(Dynamic System)의 은닉 상태(Hidden State)와 측정 가능한 출력(Measurable Outputs)을 구분한다. 이러한 구분을 통해 직접 관측할 수 없거나 불확실성 없이 측정하기 어려운 물리량(Physical Quantities)을 추정할 수 있다.

전통적인 칼만 필터(Conventional Kalman Filter)는 예측 단계(Prediction Stage)와 측정 갱신 단계(Measurement Update Stage)를 통해 동작한다. 예측 단계에서는 상태 전이 모델(State Transition Model)이 다음 시스템 상태와 이에 관련된 불확실성을 추정한다. 측정 갱신 단계에서는 새롭게 획득한 관측값을 예측 측정값(Predicted Measurements)과 비교하고, 예측과 측정의 상대적 불확실성(Relative Uncertainty)에 따라 상태 추정값(State Estimate)을 보정한다.

칼만 이득(Kalman Gain)은 새롭게 입력되는 측정값이 갱신된 상태 추정값(Updated State Estimate)에 얼마나 강하게 영향을 미치는지를 결정한다. 측정 불확실성(Measurement Uncertainty)이 상대적으로 높은 경우 필터는 예측된 상태(Predicted State)에 더 큰 비중을 둔다. 측정값이 예측값에 비해 신뢰성이 높은 경우에는 관측 정보(Observed Information)에 더 큰 가중치를 부여한다. 이러한 적응형 가중 메커니즘(Adaptive Weighting Mechanism)은 변화하는 불확실성 조건에서도 일관된 추정을 지원한다.

표준 칼만 필터(Standard Kalman Filter)는 올바르게 정의된 선형 동역학(Linear Dynamics)과 가우시안 잡음(Gaussian Noise) 가정하에서 최적의 최소 평균 제곱 오차 상태 추정(Minimum Mean Squared Error State Estimation)을 제공한다. 비선형 동적 시스템(Nonlinear Dynamic System)은 확장 칼만 필터(Extended Kalman Filter, EKF)와 무향 칼만 필터(Unscented Kalman Filter, UKF) 등의 확장 기법을 통해 처리할 수 있다. 이러한 방법은 비선형 상태 전이(Nonlinear State Transition)와 관측 관계(Observation Relationship)를 수용하기 위해 서로 다른 근사화(Approximation) 기법을 도입한다.

칼만 필터링(Kalman Filtering)은 로봇공학(Robotics), 자율 항법(Autonomous Navigation), 산업 모니터링(Industrial Monitoring), 센서 융합(Sensor Fusion)에서 특히 중요하다. 이동 로봇(Mobile Robot)은 휠 인코더 측정값(Wheel Encoder Measurements), 관성 센서 측정값(Inertial Sensor Readings), 위치 관측값(Position Observations)을 결합하여 위치(Position), 속도(Velocity), 자세(Orientation)를 추정할 수 있다. 재귀적 추정(Recursive Estimation)은 전체 과거 관측 시퀀스를 반복적으로 처리하지 않고도 시스템이 내부 표현(Internal Representation)을 지속적으로 갱신할 수 있도록 한다.

고전적 시계열 모델(Classical Time Series Models)은 해석 가능성(Interpretability), 계산 효율성(Computational Efficiency), 비교적 적은 데이터 요구량(Data Requirements)으로 인해 여전히 중요한 가치를 지닌다. AR, MA, ARIMA 모델은 통계적 예측(Statistical Forecasting)을 위한 구조화된 메커니즘을 제공하며, 칼만 필터는 불확실성하에서 동적 상태 추정(Dynamic State Estimation)을 지원한다. 이러한 모델의 가정은 고도로 비선형적인 환경에서 성능을 제한할 수 있지만, 고급 시퀀스 모델링(Advanced Sequence Modeling)과 피지컬 AI 시스템(Physical AI Systems)을 위한 필수적인 기반과 신뢰성 있는 기준 모델(Reliable Baselines)을 확립한다.

## 05.02 Deep Learning Approaches

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

시계열 모델링(Time Series Modeling)에 대한 딥러닝 접근법(Deep Learning Approaches)은 순차적 관측값으로부터 복잡한 시간적 관계를 자동으로 학습할 수 있도록 함으로써 고전적 통계 방법(Classical Statistical Methods)을 확장한다. 사전에 정의된 선형 방정식(Linear Equations)이나 고정된 통계적 가정(Statistical Assumptions)에만 의존하는 대신, 심층 신경망(Deep Neural Networks)은 과거 의존성(Historical Dependencies), 변수 간 상호작용(Interactions among Variables), 동적 시스템(Dynamic Systems) 내부의 변화하는 패턴을 포착하는 비선형 표현(Nonlinear Representation)을 구축한다.

순환 신경망(Recurrent Neural Network, RNN), 장단기 기억 신경망(Long Short-Term Memory, LSTM), 시퀀스-투-시퀀스 구조(Sequence-to-Sequence Architecture, Seq2Seq), 하이브리드 모델(Hybrid Model)은 딥러닝 기반 시계열 분석(Deep Learning-Based Time Series Analysis)의 중요한 접근법을 나타낸다. 이러한 구조는 과거 정보의 유지, 순차적 입력의 처리, 미래 예측값의 생성을 위한 서로 다른 메커니즘을 제공한다. 각 접근법의 효과는 데이터의 특성, 예측 목표(Forecasting Objectives), 계산 요구사항(Computational Requirements)에 따라 달라진다.

일반적으로 RNN으로 약칭되는 순환 신경망(Recurrent Neural Network)은 시계열 데이터를 처리하기 위한 기본적인 구조를 제공한다. RNN은 새로운 관측값이 입력될 때마다 갱신되는 은닉 상태(Hidden State)를 유지한다. 이러한 은닉 상태는 현재 입력의 정보와 이전 시간 단계(Time Steps)에서 유지된 정보를 결합함으로써 신경망이 관측된 시간적 과정(Temporal Process)의 지속적으로 변화하는 표현을 구축할 수 있도록 한다.

순환 메커니즘(Recurrent Mechanism)은 RNN이 서로 다른 시간 단계에 걸쳐 모델 매개변수(Model Parameters)를 공유할 수 있도록 한다. 각각의 관측값에 독립적인 매개변수를 할당하는 대신, 동일한 변환(Transformation)이 전체 시퀀스에 걸쳐 반복적으로 적용된다. 이러한 매개변수 공유 구조(Parameter-Sharing Structure)는 순환 신경망이 서로 다른 길이의 시퀀스를 처리하면서 여러 관측 구간(Observation Intervals)에 걸쳐 반복적으로 나타날 수 있는 시간적 관계를 학습할 수 있도록 한다.

시계열 예측(Time Series Forecasting)에서 RNN은 일반적으로 과거 관측 윈도우(Historical Observation Window)를 입력받아 하나 또는 여러 미래 시간 단계에 대한 예측값을 생성한다. 다변량 예측(Multivariate Forecasting)의 경우 각 입력에는 온도(Temperature), 압력(Pressure), 진동(Vibration), 전류(Electrical Current)를 포함하는 여러 측정값이 포함될 수 있다. 순환 은닉 상태(Recurrent Hidden State)는 이러한 측정값을 통합하여 변수 간 상호작용과 시간에 따른 변화를 포착한다.

RNN의 학습에는 시간 역전파(Backpropagation Through Time, BPTT)가 사용되며, 이는 시간에 따라 펼쳐진 순환 연산(Unfolded Recurrent Computation)을 통해 예측 오차를 역방향으로 전파한다. 이렇게 계산된 기울기(Gradient)는 공유 신경망 매개변수(Shared Network Parameters)를 갱신하는 데 사용된다. 이러한 절차는 순차적 관측값으로부터 학습할 수 있도록 하지만, 반복적인 기울기 곱셈(Gradient Multiplication)은 특히 모델이 긴 입력 시퀀스를 처리할 때 기울기 소실(Vanishing Gradient) 또는 기울기 폭주(Exploding Gradient)를 발생시킬 수 있다.

실용적인 RNN 구현(RNN Implementation)은 일반적으로 슬라이딩 윈도우(Sliding Window)를 사용하여 연속적인 시계열 관측값을 지도학습 표본(Supervised Learning Samples)으로 변환한다. 각각의 표본은 과거 입력 시퀀스(Historical Input Sequence)와 이에 대응하는 예측 목표값(Prediction Target)을 포함한다. 입력 텐서(Input Tensor)는 일반적으로 배치 크기(Batch Size), 시퀀스 길이(Sequence Length), 특징 차원(Feature Dimension)에 따라 구성되며, 이를 통해 딥러닝 프레임워크(Deep Learning Framework)가 학습 과정에서 여러 시간적 시퀀스를 처리할 수 있다.

일반적으로 LSTM으로 약칭되는 장단기 기억 신경망(Long Short-Term Memory)은 전용 메모리 셀(Memory Cell)과 특수한 게이트 메커니즘(Gating Mechanism)을 도입하여 기존 순환 신경망 구조를 확장한다. 이러한 메커니즘은 어떠한 과거 정보를 유지하고 갱신하거나 폐기해야 하는지를 제어한다. 이러한 구조는 비교적 긴 관측 구간에 걸쳐 존재하는 시간적 의존성(Temporal Dependency)을 학습할 때 기존 RNN이 가지는 한계를 완화하는 데 도움이 된다.

LSTM 구조(LSTM Architecture)는 입력 게이트(Input Gate), 망각 게이트(Forget Gate), 출력 게이트(Output Gate)를 포함하며, 이들은 메모리 셀을 통한 정보 흐름(Information Flow)을 종합적으로 제어한다. 입력 게이트는 새로운 정보의 반영을 제어하고, 망각 게이트는 이전 메모리를 얼마나 보존할 것인지를 결정하며, 출력 게이트는 은닉 상태를 통해 외부로 전달되는 정보를 제어한다. 이러한 연산은 순차적 처리(Sequential Processing) 과정에서 선택적 정보 유지(Selective Information Retention)를 지원한다.

LSTM 예측(LSTM Forecasting)은 미래 관측값이 최근 측정값뿐만 아니라 더 긴 기간에 걸쳐 축적된 과거 상태에도 의존하는 경우에 특히 유용하다. 예를 들어 산업용 장비의 열화(Industrial Equipment Degradation)는 여러 운영 주기(Operating Cycles)에 걸쳐 점진적으로 진행될 수 있으며, 단기적인 센서 변동(Sensor Fluctuation)은 기계적 부하(Mechanical Load)의 즉각적인 변화를 반영한다. LSTM은 이러한 서로 다른 시간적 영향(Temporal Influences)을 결합하는 표현을 학습할 수 있다.

LSTM의 예측 구성(Forecasting Configuration)은 요구되는 예측 범위(Prediction Horizon)에 따라 달라진다. 단일 단계 예측 모델(Single-Step Forecasting Model)은 다음 관측값을 추정하는 반면, 다중 단계 예측 모델(Multi-Step Forecasting Model)은 여러 미래 관측값을 예측한다. 다중 단계 예측값은 이전 예측값을 모델에 다시 입력하는 재귀적 방식(Recursive Approach)이나 공유된 과거 표현(Historical Representation)으로부터 여러 미래 값을 직접 생성하는 방식을 통해 얻을 수 있다.

재귀적 예측(Recursive Forecasting)은 단일 단계 모델을 반복적으로 적용하여 서로 다른 예측 범위에 대한 예측값을 생성할 수 있으므로 유연성을 제공한다. 그러나 후속 추론 단계(Inference Steps)에서 실제 관측값이 추정값으로 대체됨에 따라 예측 오차(Prediction Errors)가 누적될 수 있다. 직접 다중 범위 예측(Direct Multi-Horizon Forecasting)은 이러한 피드백 메커니즘(Feedback Mechanism)을 줄일 수 있지만, 모델이 여러 미래 시간 위치에 대응하는 관계를 동시에 학습해야 한다.

실용적인 LSTM 구현(LSTM Implementation)을 위해서는 입력 윈도우 길이(Input Window Length), 은닉 상태 차원(Hidden State Dimension), 신경망 깊이(Network Depth), 학습률(Learning Rate), 정규화 전략(Regularization Strategies)을 신중하게 선택해야 한다. 더 긴 입력 윈도우는 추가적인 과거 맥락(Historical Context)을 제공할 수 있지만 계산 비용(Computational Cost)과 학습 복잡도(Training Complexity)를 증가시킨다. 드롭아웃(Dropout), 기울기 클리핑(Gradient Clipping), 조기 종료(Early Stopping), 적절한 정규화(Normalization)는 학습 안정성(Training Stability)을 향상시키고 과적합(Overfitting)의 위험을 줄일 수 있다.

일반적으로 Seq2Seq 예측으로 약칭되는 시퀀스-투-시퀀스 예측(Sequence-to-Sequence Forecasting)은 인코더-디코더 구조(Encoder-Decoder Architecture)를 통해 순환 모델링(Recurrent Modeling)을 확장한다. 인코더(Encoder)는 과거 관측값을 처리하여 입력 시퀀스의 맥락적 표현(Contextual Representation)을 구축한다. 디코더(Decoder)는 이러한 표현을 사용하여 미래 관측값을 생성하며, 이를 통해 입력 시퀀스 길이(Input Sequence Length)와 출력 예측 범위(Output Prediction Horizon)를 독립적으로 구성할 수 있다.

Seq2Seq 학습(Seq2Seq Training) 과정에서는 디코더 자체의 예측값 대신 이전 시간 단계의 실제 목표값(Actual Target Values)을 디코더에 제공하기 위해 교사 강요(Teacher Forcing)를 사용할 수 있다. 이러한 전략은 최적화 효율성(Optimization Efficiency)과 학습 안정성을 향상시킬 수 있다. 그러나 학습 조건(Training Conditions)과 추론 조건(Inference Conditions) 사이의 차이는 노출 편향(Exposure Bias)을 발생시킬 수 있으며, 디코더가 자기회귀 방식(Autoregressive Approach)으로 동작할 때 예측 오차가 누적되는 원인이 될 수 있다.

어텐션 메커니즘(Attention Mechanism)은 디코더가 단일 고정 길이 표현(Fixed-Length Representation)에만 의존하는 대신 여러 인코더 상태(Encoder States)에 접근할 수 있도록 함으로써 Seq2Seq 예측을 더욱 향상시킬 수 있다. 이러한 기능은 서로 다른 예측 위치(Forecast Positions)와 관련된 과거 관측값을 식별하는 데 도움이 되며, 특히 시간적 의존성이 긴 입력 시퀀스 또는 반복적인 운영 패턴(Recurring Operational Patterns)에 걸쳐 분포하는 경우에 유용하다.

하이브리드 모델(Hybrid Model)은 딥러닝 구조(Deep Learning Architecture)를 고전적 통계 방법(Classical Statistical Methods), 신호 처리 기법(Signal Processing Techniques), 도메인 특화 물리 모델(Domain-Specific Physical Models)과 결합한다. 주요 목적은 단일 구조가 시계열의 모든 구성 요소를 설명하도록 요구하는 대신 상호 보완적인 모델링 능력(Complementary Modeling Capabilities)을 활용하는 것이다. 각각의 구성 요소가 적절하게 설계된 경우 이러한 결합은 유연성(Flexibility), 해석 가능성(Interpretability), 강건성(Robustness)을 향상시킬 수 있다.

ARIMA-LSTM 하이브리드(ARIMA-LSTM Hybrid)는 통계 모델과 신경망 통합(Statistical and Neural Network Integration)의 대표적인 사례를 제공한다. ARIMA 모델은 먼저 선형 시간적 관계(Linear Temporal Relationships)를 추정하고, LSTM은 잔차 시퀀스(Residual Sequence)에 남아 있는 예측 가능한 비선형 패턴(Nonlinear Patterns)을 학습할 수 있다. 최종 예측값은 두 구성 요소의 출력을 결합하여 생성되지만, 성능 향상 여부는 잔차에 학습 가능한 의미 있는 정보가 포함되어 있는지에 따라 달라진다.

하이브리드 구조(Hybrid Architecture)는 합성곱 계층(Convolutional Layers)과 순환 신경망(Recurrent Neural Networks)을 결합할 수도 있다. 1차원 합성곱 계층(One-Dimensional Convolutional Layers)은 국소적 시간 특징(Local Temporal Features)을 추출하며, 순환 계층(Recurrent Layers)은 더 긴 관측 구간에 걸친 의존성을 모델링한다. 산업용 진동 분석(Industrial Vibration Analysis)에서 이러한 결합은 짧은 지속 시간을 가지는 신호 패턴(Signal Patterns)과 장비 상태의 점진적인 변화를 함께 포착하여 예측 및 이상 탐지(Anomaly Detection)를 지원할 수 있다.

물리 정보 기반 하이브리드 모델(Physics-Informed Hybrid Model)은 물리 방정식(Physical Equations), 시스템 제약조건(System Constraints), 상태 추정 방법(State Estimation Methods)을 신경망 기반 예측(Neural Network-Based Forecasting)에 통합한다. 예를 들어 칼만 필터(Kalman Filter)는 로봇 플랫폼(Robotic Platform)의 현재 상태를 추정하고, LSTM은 물리 모델(Physical Model)에서 충분히 표현되지 않은 비선형 잔차 동역학(Nonlinear Residual Dynamics)을 예측할 수 있다. 이러한 통합은 알려진 시스템 행동(System Behavior)과의 일관성을 향상시킬 수 있다.

딥러닝 기반 시계열 모델(Deep Learning-Based Time Series Models)의 신뢰성 있는 평가(Reliable Evaluation)를 위해서는 시간 순서 기반 데이터셋 분할(Chronological Dataset Partitioning)과 미래 정보 누출(Future Information Leakage)의 엄격한 방지가 필요하다. 정규화 매개변수(Normalization Parameters)는 학습 데이터(Training Data)로부터 추정해야 하며, 검증(Validation)과 테스트(Testing)는 현실적인 예측 조건을 재현해야 한다. 예측 정확도(Predictive Accuracy)는 서로 다른 예측 범위에 걸쳐 비교하고, 고전적 통계 모델 및 단순 지속성 기준 모델(Persistence Baselines)과 비교하여 평가해야 한다.

딥러닝 접근법(Deep Learning Approaches)은 복잡한 다변량 관측값(Multivariate Observations)을 포함하는 산업 예측(Industrial Forecasting), 예지 보전(Predictive Maintenance), 스마트 인프라(Smart Infrastructure), 피지컬 AI 시스템(Physical AI Systems)에서 특히 높은 가치를 지닌다. 그러나 예측 성능과 함께 계산 요구사항(Computational Requirements), 데이터 의존성(Data Dependency), 제한적인 해석 가능성(Limited Interpretability)도 고려해야 한다. RNN, LSTM, Seq2Seq 구조 및 하이브리드 모델은 신뢰성 있는 시간적 지능 시스템(Temporal Intelligence Systems)을 구축하기 위한 상호 보완적인 기반을 제공한다.

## 05.03 Feature Engineering

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

특징 공학(Feature Engineering)은 시간 순서에 따른 관측값을 통계적 분석(Statistical Analysis)과 기계학습(Machine Learning)에 적합한 정보 표현(Informative Representation)으로 변환하는 시계열 모델링(Time Series Modeling)의 핵심 구성 요소이다. 주로 변수 간 관계에 초점을 맞추는 일반적인 특징 공학과 달리, 시계열 특징 공학(Time Series Feature Engineering)은 시간 순서(Temporal Order), 과거 의존성(Historical Dependencies), 각 예측 시점에서의 정보 가용성(Information Availability)을 명시적으로 보존해야 한다.

시계열 특징 공학의 주요 목적은 원시 관측값(Raw Observations)에서 즉각적으로 식별하기 어려운 의미 있는 시간적 패턴(Temporal Patterns)을 드러내는 것이다. 시차 특징(Lag Features), 이동 통계량(Rolling Statistics), 외부 변수(External Variables)는 과거 상태(Historical Conditions), 국소적 통계 행동(Local Statistical Behavior), 맥락적 영향(Contextual Influences)을 표현하기 위한 상호 보완적인 메커니즘을 제공한다. 이러한 표현은 예측 정확도(Forecasting Accuracy), 이상 탐지(Anomaly Detection), 운영 의사결정(Operational Decision-Making)을 향상시킬 수 있다.

시차 특징(Lag Features)은 지정된 예측 시점을 기준으로 시계열을 시간적으로 이동시켜 과거 관측값(Historical Observations)을 표현한다. 예를 들어 하나의 시간 단계에 해당하는 시차(Lag)는 직전 관측값을 나타내며, 24개의 시간 단계에 해당하는 시차는 시간별 데이터셋(Hourly Dataset)에서 전날 동일한 시간의 관측값을 나타낼 수 있다. 이러한 특징은 모델이 내부 순환 메모리 메커니즘(Internal Recurrent Memory Mechanism) 없이도 과거 정보에 명시적으로 접근할 수 있도록 한다.

적절한 시차 간격(Lag Interval)의 선택은 기반 과정(Underlying Process)의 시간적 특성(Temporal Characteristics)에 따라 달라진다. 단기 시차(Short-Term Lag)는 즉각적인 의존성을 포착하는 반면, 장기 시차(Long-Term Lag)는 지연 효과(Delayed Effects), 반복 패턴(Recurring Patterns), 지속적인 시스템 행동(Persistent System Behavior)을 표현한다. 전력 수요 예측(Electricity Demand Forecasting)에서는 시간별, 일별, 주별 시차 특징을 결합하여 서로 다른 시간적 규모(Temporal Scale)에 걸친 소비 패턴(Consumption Patterns)에 관한 정보를 제공할 수 있다.

자기상관 분석(Autocorrelation Analysis)은 잠재적으로 유용한 시차 특징을 식별하기 위한 통계적 기반(Statistical Foundation)을 제공한다. 자기상관함수(Autocorrelation Function, ACF)는 서로 다른 시간 간격으로 분리된 관측값 사이의 관계를 측정하며, 편자기상관함수(Partial Autocorrelation Function, PACF)는 중간 시차의 영향을 고려한 이후 관측값 사이의 직접적인 선형 관계(Direct Linear Relationship)를 추정한다. 이러한 방법은 후속 모델 개발(Model Development)에 활용할 후보 시차 간격을 식별하는 데 도움이 된다.

시차 특징(Lag Features)은 일반적인 기계학습 알고리즘(Machine Learning Algorithms)을 시계열 예측에 적용할 때 특히 중요하다. 선형 회귀(Linear Regression), 랜덤 포레스트(Random Forest), 그래디언트 부스팅(Gradient Boosting), 다층 퍼셉트론(Multilayer Perceptron, MLP)은 독립적인 표본 사이에서 본질적으로 시간적 메모리(Temporal Memory)를 유지하지 않는다. 과거 관측값을 입력 특징(Input Features)으로 포함함으로써 이러한 알고리즘은 구조화된 지도학습 프레임워크(Supervised Learning Framework) 내에서 시간적 관계를 학습할 수 있다.

다변량 시계열 모델링(Multivariate Time Series Modeling)은 시차 특징 공학(Lag Feature Engineering)을 여러 관측 변수(Observed Variables)로 확장한다. 예를 들어 산업용 장비 모니터링 시스템(Industrial Equipment Monitoring System)은 온도(Temperature), 진동(Vibration), 회전 속도(Rotational Speed), 전류(Electrical Current), 기계적 부하(Mechanical Load)의 이전 측정값을 포함할 수 있다. 변수 간 시차 특징(Cross-Variable Lag Features)은 서로 다른 측정값 사이의 지연된 관계(Delayed Relationships)와 이러한 관계가 미래 시스템 행동에 미치는 영향을 식별할 수 있도록 한다.

과도한 시차 특징 생성(Excessive Lag Feature Generation)은 특징 차원(Feature Dimensionality), 계산 요구사항(Computational Requirements), 과적합(Overfitting)의 위험을 증가시킬 수 있다. 인접한 시차 값은 강한 상관관계(Correlation)를 나타낼 수 있으며, 이로 인해 중복 정보(Redundant Information)와 다중공선성(Multicollinearity)이 발생할 수 있다. 특징 선택(Feature Selection), 정규화(Regularization), 도메인 지식(Domain Knowledge), 시간 순서 기반 검증(Chronological Validation)은 충분한 예측 정보를 제공하는 간결한 과거 관측값 집합을 식별하는 데 도움이 된다.

이동 통계량(Rolling Statistics)은 이동 관측 윈도우(Moving Observation Window) 내에서 시계열의 행동을 요약한다. 개별 과거 관측값을 독립적으로 표현하는 대신, 이러한 특징은 최근 관측값의 종합적인 통계적 특성(Aggregate Statistical Characteristics)을 설명한다. 일반적인 이동 통계량에는 이동평균(Rolling Mean), 이동 표준편차(Rolling Standard Deviation), 이동 분산(Rolling Variance), 이동 최솟값(Rolling Minimum), 이동 최댓값(Rolling Maximum), 이동 중앙값(Rolling Median) 등이 포함된다.

이동평균(Rolling Mean)은 지정된 윈도우 내의 관측값을 평균화함으로써 국소적 시간 행동(Local Temporal Behavior)에 대한 평활화된 표현(Smoothed Representation)을 제공한다. 이러한 연산은 단기 변동(Short-Term Fluctuations)의 영향을 줄이고 기반 추세(Underlying Trend)를 드러낼 수 있다. 산업용 온도 모니터링(Industrial Temperature Monitoring)에서 수 분에 걸쳐 계산된 이동평균은 개별 센서 측정값(Sensor Measurements)보다 열적 상태(Thermal Conditions)에 대한 더욱 안정적인 표현을 제공할 수 있다.

이동 표준편차(Rolling Standard Deviation)는 이동 윈도우 내에서 관측값의 변동성(Variability)을 측정하고 국소적 신호 안정성(Local Signal Stability)에 관한 정보를 제공한다. 증가하는 변동성은 변화하는 운영 조건(Operating Conditions), 기계적 불안정성(Mechanical Instability), 새롭게 발생하는 장비 이상(Emerging Equipment Abnormalities)을 나타낼 수 있다. 이동평균과 이동 표준편차 특징을 결합하면 모델이 평균적 행동(Average Behavior)의 변화와 신호 산포도(Signal Dispersion)의 변화를 구분할 수 있다.

이동 최솟값(Rolling Minimum)과 이동 최댓값(Rolling Maximum) 특징은 지정된 과거 시간 구간(Historical Interval) 내에서 관측된 극단값(Extreme Values)을 설명한다. 일반적으로 이동 범위(Rolling Range)라고 불리는 두 값의 차이는 국소적 변동(Local Fluctuations)의 크기를 나타낸다. 이러한 특징은 일시적인 극한 조건(Temporary Extreme Conditions)이 운영 성능(Operational Performance)에 관한 중요한 정보를 포함할 수 있는 장비 모니터링(Equipment Monitoring), 에너지 관리(Energy Management), 로봇 원격 측정(Robotic Telemetry)에서 특히 유용하다.

이동 윈도우 크기(Rolling Window Size)의 선택은 생성되는 통계적 표현(Statistical Representation)의 시간 해상도(Temporal Resolution)를 결정한다. 짧은 윈도우(Short Window)는 변화하는 조건에 신속하게 반응하지만 측정 잡음(Measurement Noise)에 민감할 수 있다. 긴 윈도우(Long Window)는 더욱 평활화되고 안정적인 표현을 제공하지만 급격한 전이(Abrupt Transitions)를 감출 수 있다. 여러 이동 윈도우 크기를 사용하면 서로 다른 시간적 규모(Temporal Scale)와 관련된 상호 보완적인 패턴을 포착할 수 있다.

이동 통계량의 실용적인 구현(Practical Implementation)은 파이썬(Python)의 Pandas와 같은 데이터 처리 라이브러리(Data Processing Library)를 사용하여 개발할 수 있다. 이동 연산(Rolling Operation)은 이동 관측 윈도우를 정의하며, 집계 함수(Aggregation Functions)는 각 위치에 대한 통계량(Statistical Quantities)을 계산한다. 시프트 연산(Shift Operation)은 이동 특징(Rolling Features)이 예측 시점에 사용 가능한 관측값만을 포함하도록 보장함으로써 의도하지 않은 미래 정보 누출(Future Information Leakage)을 방지할 수 있다.

외부 변수(External Variables)는 시계열에 영향을 미치지만 반드시 해당 시계열의 과거 관측값으로부터 도출되지는 않는 맥락 정보(Contextual Information)를 표현한다. 흔히 외생 변수(Exogenous Variables) 또는 외부 회귀 변수(External Regressors)라고 불리는 이러한 변수에는 환경 조건(Environmental Conditions), 달력 정보(Calendar Information), 운영 일정(Operational Schedules), 경제 지표(Economic Indicators), 제어 명령(Control Commands) 등이 포함될 수 있다. 이러한 변수를 포함하면 시간적 변화를 유발하는 요인에 대한 표현을 개선할 수 있다.

달력 기반 변수(Calendar-Based Variables)는 반복적인 인간 활동(Human Activities)이나 운영 일정을 나타내는 시계열에 유용한 맥락 정보를 제공한다. 하루 중 시간(Hour of Day), 요일(Day of Week), 월(Month), 공휴일(Public Holidays), 근무일 지표(Working-Day Indicators)와 같은 특징은 수요(Demand)와 시스템 활용률(System Utilization)의 예측 가능한 변동을 표현할 수 있다. 순환 인코딩(Cyclical Encoding)은 자정과 그 직전 시간 사이의 근접성과 같이 시간적 범주(Temporal Categories) 사이의 주기적 관계(Periodic Relationships)를 보존할 수 있다.

환경 변수(Environmental Variables)는 외부 물리적 조건(External Physical Conditions)의 영향을 받는 시스템의 예측에서 특히 중요하다. 온도(Temperature), 습도(Humidity), 강수량(Precipitation), 일사량(Solar Radiation), 풍속(Wind Speed)은 전력 소비량(Electricity Consumption), 교통 수요(Transportation Demand), 농업 생산(Agricultural Production), 실외 로봇 운영(Outdoor Robotic Operations)에 상당한 영향을 미칠 수 있다. 이러한 변수를 통합하면 예측 모델이 과거 목표 변수의 관측값(Historical Target Observations)을 넘어 환경적 영향(Environmental Influences)을 고려할 수 있다.

운영 변수(Operational Variables)는 산업 시스템 또는 자율 시스템(Autonomous Systems)의 내부 조건(Internal Conditions)과 제어 입력(Control Inputs)을 설명한다. 기계 운영 모드(Machine Operating Modes), 생산 일정(Production Schedules), 액추에이터 명령(Actuator Commands), 적재 중량(Payload Weight), 유지보수 기록(Maintenance Records)은 센서 측정값의 변화에 대한 의미 있는 설명을 제공할 수 있다. 이러한 변수는 운영 변화에 따른 예상된 반응(Expected Responses)을 장비 열화(Equipment Degradation) 또는 시스템 결함(System Faults)과 관련된 비정상 행동(Abnormal Behavior)으로부터 구분하는 데 도움이 된다.

외부 변수를 통합할 때 중요하게 고려해야 할 사항은 실제 예측 과정에서 해당 변수의 가용성(Availability)이다. 달력 정보와 예정된 생산 목표(Scheduled Production Targets)와 같은 일부 변수는 사전에 알 수 있다. 반면 미래 기상 조건(Future Weather Conditions)과 장비 부하(Equipment Loads)를 포함하는 다른 변수는 별도의 예측(Separate Forecasts)이나 시나리오 가정(Scenario Assumptions)이 필요할 수 있다. 평가 과정에서 실제 미래 측정값(Actual Future Measurements)을 사용하면 예측 성능(Predictive Performance)에 대한 잘못된 추정 결과가 발생할 수 있다.

효과적인 특징 공학(Effective Feature Engineering)을 위해서는 일관된 시간적 정렬(Temporal Alignment), 적절한 정규화(Normalization), 결측 관측값(Missing Observations)에 대한 신중한 처리가 필요하다. 시차 특징과 이동 통계량은 시퀀스의 시작 부분에서 자연스럽게 사용할 수 없는 값을 발생시키며, 외부 데이터 소스(External Data Sources)는 서로 다른 샘플링 주파수(Sampling Frequencies)로 동작할 수 있다. 전처리 절차(Preprocessing Procedures)는 미래 시간 단계의 정보를 도입하지 않으면서 관측값의 시간적 의미(Temporal Meaning)를 보존해야 한다.

설계된 특징(Engineered Features)의 효과는 시간 순서 기반 검증(Chronological Validation), 기준 모델 비교(Baseline Comparison), 체계적인 절제 연구(Systematic Ablation Studies)를 통해 평가해야 한다. 개별 특징 그룹(Feature Groups)을 제거함으로써 과거 관측값, 이동 통계량, 외부 변수의 상대적 기여도(Relative Contribution)를 확인할 수 있다. 피지컬 AI 시스템(Physical AI Systems)에서 이러한 상호 보완적인 표현은 과거 측정값과 변화하는 운영 조건을 연결함으로써 신뢰성 있는 예측(Reliable Forecasting), 상태 추정(State Estimation), 예지 보전(Predictive Maintenance), 적응형 제어(Adaptive Control)를 지원한다.

## 05.04 Anomaly Detection

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

시계열 모델링(Time Series Modeling)에서 이상 탐지(Anomaly Detection)는 예상되는 시스템 행동(Expected System Behavior)으로부터 크게 벗어나는 관측값이나 시간적 패턴(Temporal Patterns)을 식별하는 과정이다. 독립적인 관측값에 적용되는 일반적인 이상 탐지와 달리, 시계열 이상 탐지(Time Series Anomaly Detection)는 과거 의존성(Historical Dependencies), 시간적 맥락(Temporal Context), 반복 패턴(Recurring Patterns), 여러 관측 변수 사이의 동적 관계(Dynamic Relationships)를 고려해야 한다.

시계열 이상 탐지의 주요 목적은 측정 잡음(Measurement Noise), 환경 변화(Environmental Changes), 운영 변동성(Operational Variability)으로 인해 발생하는 일반적인 변동으로부터 의미 있는 이상 현상을 구분하는 것이다. 통계적 방법(Statistical Methods), 장단기 기억 오토인코더(Long Short-Term Memory Autoencoder), 예측 오차 기반 방법(Forecast Error Methods)은 통계적 편차(Statistical Deviations), 재구성 오차(Reconstruction Errors), 예측 불일치(Prediction Discrepancies)를 통해 비정상 행동을 식별하기 위한 상호 보완적인 메커니즘을 제공한다.

시계열 이상 현상(Time Series Anomalies)은 일반적으로 점 이상(Point Anomaly), 맥락적 이상(Contextual Anomaly), 집단적 이상(Collective Anomaly)으로 분류할 수 있다. 점 이상은 예상값으로부터 크게 벗어나는 개별 관측값을 나타낸다. 맥락적 이상은 특정 시간적 조건이나 운영 조건에서만 비정상적으로 나타나는 반면, 집단적 이상은 결합된 행동이 정상 패턴(Normal Patterns)으로부터 벗어나는 일련의 관측값을 나타낸다.

통계적 이상 탐지 방법(Statistical Anomaly Detection Methods)은 측정값을 사전에 정의되거나 추정된 통계적 특성(Statistical Characteristics)과 비교하여 비정상 관측값을 식별한다. 이러한 방법은 일반적으로 과거 관측값을 사용하여 정상 행동(Normal Behavior)에 대한 표현을 구축하고, 새롭게 획득한 측정값이 허용 가능한 통계적 경계(Statistical Boundaries)를 초과하는지를 판단한다. 계산의 단순성(Computational Simplicity)과 해석 가능성(Interpretability)은 이러한 방법이 산업용 모니터링 응용 분야(Industrial Monitoring Applications)에서 중요한 가치를 가지도록 한다.

표준점수 방법(Z-Score Method)은 이상 탐지를 위한 가장 기본적인 통계적 접근법 중 하나이다. 이 방법은 관측값과 추정된 평균(Estimated Mean) 사이의 거리를 표준편차(Standard Deviation) 단위로 측정한다. 사전에 정의된 절대 표준점수 임계값(Absolute Z-Score Threshold)을 초과하는 관측값은 이상 현상으로 분류될 수 있다. 그러나 이러한 접근법의 신뢰성은 기반 관측값의 안정성(Stability)과 분포 특성(Distributional Characteristics)에 따라 달라진다.

강건한 통계적 방법(Robust Statistical Methods)은 일반적인 평균 및 표준편차 추정값이 극단적 관측값(Extreme Observations)에 민감한 경우 대안적인 접근법을 제공한다. 중앙값(Median)과 중앙값 절대편차(Median Absolute Deviation, MAD)는 일반적인 행동에 대한 더욱 안정적인 표현을 확립할 수 있다. 이와 유사하게 사분위 범위 방법(Interquartile Range Method, IQR)은 과거 측정값의 분포를 기반으로 통계적으로 정의된 경계를 벗어나는 관측값을 식별한다.

이동 통계적 방법(Rolling Statistical Methods)은 이동 관측 윈도우(Moving Observation Window) 내에서 국소적 통계 특성(Local Statistical Characteristics)을 지속적으로 추정함으로써 기존 이상 탐지 방법을 확장한다. 이동평균(Rolling Mean)과 이동 표준편차(Rolling Standard Deviation)는 탐지 임계값(Detection Threshold)이 시스템 행동의 점진적인 변화에 대응할 수 있도록 한다. 그러나 장기간 지속되는 비정상 상태(Prolonged Abnormal Conditions)는 이러한 추정값을 오염시키고 점차 정상 행동의 표현에 포함될 수 있다.

통계적 공정 관리(Statistical Process Control, SPC)는 시계열 이상 탐지를 위한 또 다른 중요한 기반을 제공한다. 관리도(Control Chart)는 관측값이 통계적으로 설정된 관리 한계(Control Limits) 내에 유지되는지를 모니터링하며, 누적합(Cumulative Sum, CUSUM)과 지수 가중 이동평균(Exponentially Weighted Moving Average, EWMA)과 같은 방법은 지속적인 편차(Persistent Deviations)와 점진적인 변화(Gradual Shifts)를 탐지한다. 이러한 접근법은 지속적인 품질 및 장비 모니터링이 요구되는 제조 공정(Manufacturing Processes)에서 특히 유용하다.

다변량 통계적 이상 탐지(Multivariate Statistical Anomaly Detection)는 각각의 측정값을 독립적으로 평가하는 대신 여러 관측 변수 사이의 관계를 고려한다. 마할라노비스 거리(Mahalanobis Distance)는 공분산 정보(Covariance Information)를 통합하여 비정상적인 관측값 조합을 식별한다. 주성분 분석(Principal Component Analysis, PCA) 역시 지배적인 통계적 관계(Dominant Statistical Relationships)로부터의 편차 또는 비정상적으로 큰 재구성 오차(Reconstruction Errors)를 식별함으로써 이상 탐지를 지원할 수 있다.

장단기 기억 오토인코더(Long Short-Term Memory Autoencoder, LSTM Autoencoder)는 딥러닝 기반 순차적 표현 학습(Deep Learning-Based Sequential Representation Learning)을 통해 이상 탐지의 기능을 확장한다. LSTM 오토인코더는 입력 시퀀스를 잠재 표현(Latent Representation)으로 압축하는 인코더(Encoder)와 원래 시퀀스를 재구성하는 디코더(Decoder)로 구성된다. 이러한 구조는 학습 표본(Training Samples)에 대한 재구성 불일치(Reconstruction Discrepancies)를 최소화함으로써 특징적인 시간적 패턴을 학습한다.

LSTM 오토인코더 기반 이상 탐지(LSTM Autoencoder-Based Anomaly Detection)의 근본적인 가정은 주로 정상 시퀀스(Normal Sequences)를 사용하여 학습된 모델이 익숙하지 않은 비정상 패턴보다 익숙한 시간적 패턴을 더욱 정확하게 재구성할 수 있다는 것이다. 비정상 시퀀스(Anomalous Sequence)가 입력되면 학습된 잠재 표현(Learned Latent Representation)이 관측된 행동을 충분히 설명하지 못하기 때문에 재구성 오차가 증가할 수 있다.

LSTM 오토인코더의 인코더 구성 요소(Encoder Component)는 순차적 관측값(Sequential Observations)을 처리하고 내부 상태(Internal States)에 관련 시간적 의존성(Temporal Dependencies)을 포착한다. 이렇게 생성된 잠재 표현은 입력 시퀀스의 중요한 특성을 요약한다. 이후 디코더는 이러한 표현으로부터 시퀀스를 재구성하며, 이를 통해 모델은 시간적 구조(Temporal Structure)와 여러 변수 사이의 상호작용(Interactions among Variables)을 포함하는 관계를 학습할 수 있다.

재구성 오차(Reconstruction Error)는 일반적인 LSTM 오토인코더 구현에서 주요 이상 점수(Anomaly Score)를 제공한다. 평균 절대 오차(Mean Absolute Error, MAE)와 평균 제곱 오차(Mean Squared Error, MSE)는 원래 관측값과 재구성된 관측값 사이의 차이를 정량화하는 데 자주 사용된다. 이러한 오차는 시간 단계(Time Steps)와 특징 차원(Feature Dimensions)에 걸쳐 집계하거나 개별적으로 분석하여 비정상 행동과 관련된 특정 변수 및 시간 구간을 식별할 수 있다.

실용적인 LSTM 오토인코더 구현(LSTM Autoencoder Implementation)은 일반적으로 과거 관측값을 정규화(Normalization)하고 슬라이딩 윈도우(Sliding Window)를 통해 고정 길이 입력 시퀀스(Fixed-Length Input Sequences)를 구축하는 과정에서 시작된다. 모델은 입력 관측값 자체를 재구성 목표값(Reconstruction Targets)으로 사용하여 해당 시퀀스를 재현하도록 학습된다. 학습 데이터(Training Data)는 주로 정상 운영 조건(Normal Operating Conditions)을 나타내야 하며, 검증 데이터(Validation Data)는 임계값 선택(Threshold Selection)과 모델 구성(Model Configuration)을 지원한다.

시퀀스 길이(Sequence Length), 잠재 차원(Latent Dimension), 신경망 깊이(Network Depth), 재구성 손실(Reconstruction Loss)의 선택은 LSTM 오토인코더의 효과에 영향을 미친다. 지나치게 제한적인 잠재 표현은 정상적인 운영 패턴을 재구성하지 못할 수 있으며, 과도하게 높은 표현력을 가진 구조(Overly Expressive Architecture)는 비정상 시퀀스까지 지나치게 정확하게 재구성할 수 있다. 따라서 적절한 모델 용량(Model Capacity)과 정규화(Regularization)는 신뢰성 있는 이상 판별(Anomaly Discrimination)을 위해 필수적이다.

LSTM 오토인코더의 이상 임계값(Anomaly Threshold)은 정상 검증 조건(Normal Validation Conditions)에서 관측된 재구성 오차의 분포를 사용하여 설정할 수 있다. 백분위수 기반 임계값(Percentile-Based Thresholds), 강건한 통계적 경계(Robust Statistical Boundaries), 운영 조건별 임계값(Operating-Condition-Specific Thresholds)은 이러한 문제를 해결하기 위한 서로 다른 접근법을 제공한다. 임계값을 선택할 때는 오경보(False Alarms)와 미탐지 이상 현상(Undetected Abnormalities)이 초래하는 운영상의 결과(Operational Consequences)를 고려해야 한다.

예측 오차 기반 방법(Forecast Error Methods)은 실제 관측값을 과거 정보로부터 생성된 예측값과 비교하여 이상 현상을 식별한다. 관측된 시퀀스를 재현하려는 재구성 기반 접근법(Reconstruction-Based Approaches)과 달리, 예측 기반 접근법(Forecast-Based Approaches)은 해당 관측값이 실제로 획득되기 전에 미래 행동(Future Behavior)을 추정한다. 예측값과 실제 관측값 사이의 상당한 불일치는 시스템 동역학(System Dynamics)의 예상하지 못한 변화를 나타낼 수 있다.

자기회귀 모델(Autoregressive Model, AR), 자기회귀 누적 이동평균 모델(Autoregressive Integrated Moving Average Model, ARIMA), 상태 공간 모델(State-Space Model)을 포함하는 고전적 통계 예측 모델(Classical Statistical Forecasting Models)은 예측 오차 기반 이상 탐지를 위한 예상값을 제공할 수 있다. 순환 신경망(RNN), 장단기 기억 신경망(LSTM), 시퀀스-투-시퀀스(Seq2Seq) 모델과 같은 딥러닝 구조는 이러한 기능을 비선형 및 다변량 시간적 관계(Nonlinear and Multivariate Temporal Relationships)로 확장할 수 있다. 예측 구조(Forecasting Architecture)의 선택은 시스템 복잡도(System Complexity)와 운영 요구사항(Operational Requirements)에 따라 달라진다.

예측 잔차(Forecast Residuals)는 실제 관측값과 예측값 사이의 차이를 나타낸다. 안정적인 운영 조건(Stable Operating Conditions)에서 충분히 정확한 예측 모델은 예상 오차 분포(Expected Error Distribution)와 일치하는 잔차를 생성해야 한다. 비정상적으로 큰 잔차(Unusually Large Residuals), 지속적인 예측 편향(Persistent Prediction Bias), 잔차 변동성(Residual Variability)의 변화는 장비 열화(Equipment Degradation), 외부 교란(External Disturbances), 이전에 관측되지 않은 운영 조건을 나타낼 수 있다.

예측 구간(Prediction Interval)은 예측 오차 기반 이상 탐지에 대한 확률적 확장(Probabilistic Extension)을 제공한다. 점 예측값(Point Predictions)에만 의존하는 대신, 예측 모델은 지정된 포함 확률(Coverage Level)에서 미래 관측값이 존재할 것으로 예상되는 범위를 추정한다. 적절하게 보정된 예측 구간(Calibrated Prediction Intervals)을 벗어나는 관측값은 예측 불확실성(Forecasting Uncertainty)을 고려하면서 잠재적인 이상 현상으로 식별될 수 있다.

신뢰성 있는 이상 탐지(Reliable Anomaly Detection)를 위해서는 시간 순서 기반 검증(Chronological Validation), 대표성 있는 정상 운영 데이터(Representative Normal Operating Data), 희귀 사건(Rare Events)에 적합한 평가 지표(Evaluation Metrics)가 필요하다. 정밀도(Precision), 재현율(Recall), F1 점수(F1-Score), 오경보율(False Alarm Rate), 탐지 지연(Detection Delay)은 탐지 성능(Detection Performance)에 대한 상호 보완적인 관점을 제공한다. 개별 비정상 관측값이 연속적인 결함 또는 열화 사건(Continuous Fault or Degradation Event)에 속하는 경우에는 사건 수준 평가(Event-Level Evaluation)도 중요하다.

산업 환경(Industrial Environments)과 피지컬 AI 시스템(Physical AI Systems)에서 이상 탐지는 예지 보전(Predictive Maintenance), 로봇 원격 측정 모니터링(Robotic Telemetry Monitoring), 자율 항법(Autonomous Navigation), 에너지 관리(Energy Management), 운영 신뢰성(Operational Reliability)을 지원한다. 통계적 방법은 효율적이고 해석 가능한 탐지 메커니즘을 제공하며, LSTM 오토인코더는 복잡한 순차적 패턴(Complex Sequential Patterns)을 포착하고, 예측 오차 기반 방법은 예상하지 못한 동적 변화(Unexpected Dynamic Changes)를 식별한다. 이러한 방법의 적절한 통합은 더욱 신뢰성 있는 시간적 모니터링(Temporal Monitoring)과 지능형 시스템 운영(Intelligent System Operation)을 지원한다.

## 05.05 Evaluation Metrics

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

시계열 모델링(Time Series Modeling)에서 평가 지표(Evaluation Metrics)는 예측 모델(Forecasting Model)이 미래 관측값을 얼마나 정확하게 표현하는지를 평가하기 위한 정량적 메커니즘(Quantitative Mechanisms)을 제공한다. 일반적인 회귀 평가(Regression Evaluation)와 달리, 시계열 예측(Time Series Forecasting)은 시간적 의존성(Temporal Dependencies), 예측 범위(Prediction Horizons), 반복 패턴(Recurring Patterns), 변화하는 운영 조건(Operating Conditions)을 고려해야 한다. 적절한 평가 지표는 모델이 실질적인 의사결정(Decision-Making)을 위한 신뢰성 있는 정보를 제공하는지 판단하는 데 도움이 된다.

예측 평가 지표(Forecasting Evaluation Metrics)의 선택은 목표 변수(Target Variable)의 특성, 예측 오차(Prediction Errors)의 분포, 부정확한 예측이 초래하는 운영상의 결과(Operational Consequences)에 따라 달라진다. 평균 절대 오차(Mean Absolute Error, MAE), 평균 제곱 오차(Mean Squared Error, MSE), 평균 제곱근 오차(Root Mean Squared Error, RMSE), 평균 절대 백분율 오차(Mean Absolute Percentage Error, MAPE), 예측 특화 지표(Forecasting-Specific Metrics)는 예측 정확도(Predictive Accuracy), 상대적 성능(Relative Performance), 예측 신뢰성(Forecasting Reliability)에 대한 상호 보완적인 관점을 제공한다.

일반적으로 MAE로 약칭되는 평균 절대 오차(Mean Absolute Error)는 실제 관측값과 예측값 사이의 평균적인 절대 차이(Absolute Difference)를 측정한다. 개별 예측 오차를 평균화하기 전에 절댓값(Absolute Value)으로 변환함으로써 MAE는 양의 오차(Positive Errors)와 음의 오차(Negative Errors)가 서로 상쇄되는 것을 방지한다. 이렇게 계산된 지표는 일반적인 예측 오차의 크기(Magnitude of Forecasting Errors)를 직관적으로 표현한다.

MAE의 중요한 장점은 수치적 결과(Numerical Value)가 원래 목표 변수와 동일한 측정 단위(Measurement Unit)로 표현된다는 것이다. 예를 들어 산업용 모터의 온도를 섭씨온도(Degrees Celsius)로 예측하는 경우 MAE가 2라는 것은 평균 절대 예측 오차가 섭씨 2도임을 의미한다. 이러한 직접적인 해석(Direct Interpretation)은 엔지니어(Engineers)와 운영 담당자(Operational Personnel)에게 예측 성능(Forecasting Performance)을 전달할 때 MAE가 특히 유용하도록 한다.

MAE는 개별 예측 오차에 선형 페널티(Linear Penalty)를 부여하며, 이는 두 배로 큰 오차가 전체 평가 지표에 두 배만큼 기여한다는 것을 의미한다. 따라서 MAE는 일반적으로 제곱 오차 지표(Squared Error Metrics)보다 극단적인 예측 오차(Extreme Prediction Errors)에 덜 민감하다. 그러나 간헐적으로 발생하는 큰 예측 오차가 불균형적으로 심각한 운영상 또는 재정적 결과(Operational or Financial Consequences)를 초래하는 경우 이러한 특성은 단점이 될 수 있다.

일반적으로 MSE로 약칭되는 평균 제곱 오차(Mean Squared Error)는 실제 관측값과 예측값 사이의 차이를 제곱한 후 평균값을 계산한다. 개별 예측 오차를 제곱하면 모든 오차의 기여도가 음이 아닌 값(Nonnegative Value)이 되면서 더 큰 편차(Larger Deviations)에 높은 중요도를 부여할 수 있다. 이러한 수학적 특성(Mathematical Property)은 모델 학습(Model Training)이나 평가(Evaluation) 과정에서 상당한 예측 오차에 더욱 강한 페널티를 부여해야 하는 경우 MSE를 유용하게 만든다.

MSE는 미분 가능(Differentiable)하며 예측 오차에 비례하는 기울기(Gradient)를 제공하기 때문에 기계학습(Machine Learning)과 딥러닝 기반 예측(Deep Learning-Based Forecasting)에서 손실 함수(Loss Function)로 자주 사용된다. MSE를 최소화하는 것은 모델이 목표 분포(Target Distribution)의 조건부 평균(Conditional Mean)에 근접하도록 유도한다. 그러나 극단적인 관측값(Extreme Observations)과 측정 이상(Measurement Abnormalities)은 매개변수 최적화(Parameter Optimization)와 최종 평가 점수(Evaluation Score)에 불균형적으로 큰 영향을 미칠 수 있다.

일반적으로 RMSE로 약칭되는 평균 제곱근 오차(Root Mean Squared Error)는 MSE의 제곱근(Square Root)을 계산하여 얻는다. 이러한 변환(Transformation)은 큰 예측 오차에 대한 높은 민감도(Sensitivity)를 유지하면서 평가 지표를 목표 변수의 원래 측정 단위로 복원한다. 따라서 RMSE는 측정 단위 기반 오차(Measurement-Scale Errors)의 해석 가능성(Interpretability)과 제곱 오차 지표의 강한 페널티 부여 특성(Penalization Characteristics)을 결합한다.

MAE와 RMSE를 비교하면 예측 오차의 분포(Distribution of Forecasting Errors)에 관한 유용한 정보를 얻을 수 있다. 두 지표가 동일한 관측값과 일관된 가중치(Consistent Weighting)를 사용하여 계산되는 경우 RMSE는 항상 MAE보다 크거나 같다. 이러한 지표 사이에 상당한 차이가 존재한다면 일반적인 오차는 비교적 적절한 수준으로 유지되더라도 평가 데이터셋(Evaluated Dataset) 내에서 상대적으로 큰 예측 오차가 발생하고 있음을 나타낼 수 있다.

MAE, MSE, RMSE는 규모 의존적 평가 지표(Scale-Dependent Evaluation Metrics)이며, 이는 해당 지표의 수치적 결과가 목표 변수의 측정 단위와 크기에 따라 달라진다는 것을 의미한다. 따라서 서로 다른 물리량(Physical Quantities)이나 상당히 다른 운영 규모(Operating Scales)를 포함하는 예측 작업을 직접 비교하면 잘못된 해석이 발생할 수 있다. 이질적인 시계열(Heterogeneous Time Series)을 종합적으로 평가할 때는 규모 독립적 지표(Scale-Independent Metrics) 또는 적절하게 정규화된 지표(Normalized Metrics)가 필요하다.

일반적으로 MAPE로 약칭되는 평균 절대 백분율 오차(Mean Absolute Percentage Error)는 실제 관측값에 대한 예측 오차를 백분율(Percentage)로 표현한다. 이 지표는 각 예측값과 대응하는 관측값 사이의 절대 차이를 계산하고, 해당 차이를 실제 관측값의 절댓값으로 나눈 후 생성된 백분율의 평균을 계산한다. MAPE는 상대적 예측 정확도(Relative Forecasting Accuracy)에 대한 무차원 표현(Dimensionless Representation)을 제공한다.

MAPE의 백분율 기반 해석(Percentage-Based Interpretation)은 비즈니스 예측(Business Forecasting), 수요 계획(Demand Planning), 에너지 관리(Energy Management), 산업 생산 분석(Industrial Production Analysis)에서 특히 매력적이다. 예를 들어 MAPE가 5%라는 것은 절대 예측 오차가 각각 대응하는 실제 관측값의 평균 5%에 해당한다는 것을 의미한다. 이러한 표현은 서로 다른 운영 부서(Operational Departments)와 상이한 수치적 규모(Numerical Scales)를 포함하는 예측 작업 사이의 의사소통을 원활하게 할 수 있다.

직관적인 해석에도 불구하고 MAPE는 중요한 수학적 한계(Mathematical Limitations)를 가진다. 실제 관측값이 0인 경우 해당 백분율 오차(Percentage Error)는 정의되지 않는다. 실제 관측값이 0에 가까워지면 상대적으로 작은 절대 예측 오차도 매우 큰 백분율 오차를 발생시킬 수 있다. 따라서 MAPE는 간헐적 수요(Intermittent Demand), 작은 크기의 신호(Low-Magnitude Signals), 빈번하게 0에 접근하는 측정값에 대해 불안정하거나 잘못된 평가 결과를 제공할 수 있다.

MAPE는 서로 다른 실제 관측값에 대한 과대 추정(Overestimation)과 과소 추정(Underestimation)을 평가할 때 비대칭성(Asymmetry)을 도입할 수도 있다. 분모(Denominator)가 실제 관측값에 의존하기 때문에 더 작은 관측값과 관련된 오차에는 상대적으로 높은 가중치(Relative Weight)가 부여된다. 이러한 특성은 모델 선택(Model Selection)에 영향을 미칠 수 있으며, 특히 특정 양수 목표 분포(Positive-Valued Target Distributions)에서 MAPE를 직접 최소화할 경우 체계적으로 낮은 예측값(Systematically Lower Predictions)을 생성하도록 유도할 수 있다.

일반적으로 sMAPE로 약칭되는 대칭 평균 절대 백분율 오차(Symmetric Mean Absolute Percentage Error)는 실제 관측값과 예측값 모두의 크기를 사용하여 절대 오차를 정규화함으로써 대안적인 백분율 기반 평가(Percentage-Based Evaluation)를 제공한다. 일반적으로 사용되는 계산 방식은 0%에서 200% 사이의 값을 생성한다. 그러나 sMAPE 역시 두 값이 모두 0에 접근할 때 신중한 처리가 필요하며, 백분율 기반 평가의 모든 한계를 제거하지는 못한다.

일반적으로 WAPE로 약칭되는 가중 절대 백분율 오차(Weighted Absolute Percentage Error)는 절대 예측 오차의 합을 실제 관측값의 절댓값 합에 대한 비율로 계산한다. MAPE와 달리 WAPE는 각각의 관측값에 대해 개별적인 백분율 오차를 계산하지 않는다. 이러한 집계 방식(Aggregation)은 0에 가까운 개별 관측값이 미치는 불균형적인 영향을 감소시키지만, 실제 관측값의 절댓값 합이 0인 경우에는 해당 지표가 여전히 정의되지 않는다.

예측 특화 평가 지표(Forecasting-Specific Evaluation Metrics)는 기준 예측(Reference Forecasts), 시간적 구조(Temporal Structures), 예측 불확실성(Prediction Uncertainty)을 통합함으로써 기존 오차 측정 방법을 확장한다. 이러한 지표는 서로 다른 규모와 통계적 특성(Statistical Characteristics)을 가지는 여러 시계열에 걸쳐 예측 모델을 비교할 때 특히 유용하다. 또한 복잡한 예측 구조(Forecasting Architecture)가 더욱 단순한 과거 정보 기반 예측 전략(Historical Prediction Strategies)에 비해 의미 있는 성능 향상을 제공하는지 확인하는 데 도움이 된다.

일반적으로 MASE로 약칭되는 평균 절대 척도화 오차(Mean Absolute Scaled Error)는 단순 예측 방법(Naive Forecasting Method)의 과거 오차에 대한 상대적인 예측 정확도를 측정한다. 평균 절대 예측 오차를 학습 데이터셋(Training Dataset) 내에서 계산된 단순 예측 오차 기반의 척도화 계수(Scaling Factor)로 나누어 산출한다. 계절성 시계열(Seasonal Time Series)의 경우 척도화 계수는 적절한 계절성 간격(Seasonal Interval)을 사용하는 계절성 단순 예측 방법(Seasonal Naive Forecasting Method)으로부터 도출할 수 있다.

MASE 값이 1보다 작다는 것은 평가된 예측 오차가 척도화 기준(Scaling Reference)으로 사용된 과거 단순 예측 오차(Historical Naive Error)보다 작다는 것을 나타낸다. 반대로 1보다 큰 값은 그 반대의 관계를 의미한다. MASE는 규모 독립적(Scale-Independent)이기 때문에 이질적인 시계열 사이의 비교를 지원한다. 다만 분모는 0이 아니어야 하며, 기준 예측 전략(Reference Forecasting Strategy)은 해당 시계열에 적합해야 한다.

일반적으로 RMSSE로 약칭되는 평균 제곱근 척도화 오차(Root Mean Squared Scaled Error)는 제곱 예측 오차(Squared Forecasting Errors)를 통합함으로써 척도화 오차(Scaled Error)의 개념을 확장한다. 평균 제곱 예측 오차를 단순 예측 방법의 과거 평균 제곱 오차를 사용하여 정규화한 후 제곱근을 적용한다. RMSSE는 큰 예측 오차에 대한 높은 민감도를 유지하면서 여러 예측 작업을 비교해야 하는 경우에 특히 유용하다.

예측 편향(Forecast Bias)은 예측 모델이 실제 관측값을 체계적으로 과대 추정하거나 과소 추정하는지를 측정한다. 평균 오차(Mean Error, ME)는 절대 오차나 제곱 오차 대신 부호가 있는 예측 오차(Signed Prediction Errors)의 평균을 계산하여 이러한 경향을 정량화할 수 있다. 양의 오차와 음의 오차가 서로 상쇄될 수 있지만, 편향 측정(Bias Measurement)은 오차 크기 기반 평가 지표(Magnitude-Based Evaluation Metrics)가 드러내지 못하는 체계적 편차(Systematic Deviations)에 관한 중요한 상호 보완적 정보를 제공한다.

다중 예측 범위 평가(Multi-Horizon Forecasting Evaluation)는 서로 다른 미래 시간 단계에 대한 예측 정확도를 개별적으로 분석한다. 모델은 매우 정확한 단기 예측(Short-Term Predictions)을 제공하면서도 더 긴 예측 범위에서는 상당한 성능 저하(Performance Degradation)를 나타낼 수 있다. 각각의 예측 범위(Forecast Horizon)에 대해 MAE, RMSE 또는 척도화 오차를 독립적으로 계산하면 모델이 운영 목적으로 충분한 신뢰성을 유지하는 시간적 범위(Temporal Range)를 식별하는 데 도움이 된다.

확률적 예측(Probabilistic Forecasting)은 점 예측값만을 평가하는 대신 예측 분포(Predictive Distributions), 분위수(Quantiles), 불확실성 추정값(Uncertainty Estimates)을 평가하는 지표를 필요로 한다. 일반적으로 핀볼 손실(Pinball Loss)로 알려진 분위수 손실(Quantile Loss)은 과대 추정과 과소 추정에 비대칭적 페널티(Asymmetric Penalties)를 부여하여 예측된 분위수를 평가한다. 연속 순위 확률 점수(Continuous Ranked Probability Score, CRPS)는 대응하는 실제 관측 결과에 대해 전체 예측 분포의 품질을 평가한다.

예측 구간 평가(Prediction Interval Evaluation)는 경험적 포함률(Empirical Coverage)과 구간 폭(Interval Width)을 모두 고려한다. 포함률(Coverage)은 예측 구간 내에 포함되는 실제 관측값의 비율을 측정하며, 구간 폭은 불확실성 추정값의 예리성(Sharpness)을 반영한다. 지나치게 넓은 구간은 유용한 예측 정보를 제공하지 않으면서도 높은 포함률을 달성할 수 있으므로, 구간 점수(Interval Score)는 불확실성 보정(Uncertainty Calibration)과 예측 정보성(Forecasting Informativeness)을 종합적으로 평가하는 데 중요한 가치를 가진다.

신뢰성 있는 예측 평가(Reliable Forecasting Evaluation)를 위해서는 시간 순서 기반 데이터셋 분할(Chronological Dataset Partitioning), 이동 예측 기점 검증(Rolling-Origin Validation), 일관된 예측 범위(Consistent Forecast Horizons), 미래 정보 누출(Future Information Leakage)의 엄격한 방지가 필요하다. 평가 지표는 실제 배포 시나리오(Deployment Scenarios)를 재현하는 조건에서 계산되어야 한다. 피지컬 AI 시스템(Physical AI Systems)에서 절대 오차(Absolute Errors), 백분율 기반 오차(Percentage-Based Errors), 척도화 지표(Scaled Metrics), 불확실성 측정(Uncertainty Measurements)을 결합하는 것은 예측 정확도(Forecasting Accuracy), 운영 신뢰성(Operational Reliability), 지능형 의사결정(Intelligent Decision-Making)을 평가하기 위한 포괄적인 기반을 제공한다.

## 05.06 Industrial Use Cases

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

시계열 모델링(Time Series Modeling)은 과거 행동(Historical Behavior)을 이해하고, 미래 조건(Future Conditions)을 예측하며, 예상하지 못한 변화(Unexpected Changes)를 식별하는 능력에 의사결정이 의존하는 산업 응용 분야(Industrial Applications)에서 근본적인 역할을 수행한다. 금융 시스템(Financial Systems), 스마트 시티(Smart Cities), 산업용 장비(Industrial Equipment), 로봇 플랫폼(Robotic Platforms)은 운영 성능(Operational Performance), 환경적 영향(Environmental Influences), 새롭게 발생하는 위험(Emerging Risks)에 관한 가치 있는 정보를 포함하는 순차적 관측값(Sequential Observations)을 지속적으로 생성한다.

산업용 시계열 응용(Industrial Time Series Applications)은 예측 성능(Predictive Performance)을 계산 효율성(Computational Efficiency), 운영 신뢰성(Operational Reliability), 의사결정 요구사항(Decision-Making Requirements)과 함께 고려해야 한다는 점에서 실험적 예측 작업(Experimental Forecasting Tasks)과 차이가 있다. 성공적인 예측 시스템(Forecasting System)은 지속적으로 생성되는 관측값을 처리하고, 변화하는 조건을 수용하며, 불확실성(Uncertainty)을 정량화하고, 대상 응용 분야의 시간 제약조건(Time Constraints) 내에서 의미 있는 정보를 제공해야 한다.

금융 시계열 모델링(Financial Time Series Modeling)은 자산 가격(Asset Prices), 거래량(Trading Volumes), 금리(Interest Rates), 환율(Exchange Rates), 경제 지표(Economic Indicators)와 같은 순차적 관측값의 분석을 포함한다. 이러한 관측값은 시장 참여자(Market Participants), 경제 상황(Economic Conditions), 기관 활동(Institutional Activities), 외부 사건(External Events) 사이의 상호작용을 반영한다. 이러한 관측값의 통계적 특성(Statistical Characteristics)은 빈번하게 비정상성(Nonstationarity), 변화하는 변동성(Changing Volatility), 복잡한 시간적 의존성(Temporal Dependencies)을 나타낸다.

고전적 통계 모델(Classical Statistical Models)은 금융 시계열 분석(Financial Time Series Analysis)을 위한 중요한 기반을 제공한다. 자기회귀 모델(Autoregressive Model)과 자기회귀 누적 이동평균 모델(Autoregressive Integrated Moving Average Model, ARIMA)은 특정 선형 시간적 관계(Linear Temporal Relationships)를 표현할 수 있으며, 일반화 자기회귀 조건부 이분산 모델(Generalized Autoregressive Conditional Heteroskedasticity Model, GARCH)은 변화하는 조건부 변동성(Conditional Volatility)을 설명한다. 이러한 접근법은 과거 시장 행동을 이해하고 불확실성을 추정하는 데 유용하지만, 변화하는 시장 조건(Market Conditions)에서는 모델의 가정으로 인해 성능이 제한될 수 있다.

순환 신경망(Recurrent Neural Network, RNN), 장단기 기억 신경망(Long Short-Term Memory, LSTM), 시퀀스-투-시퀀스 구조(Sequence-to-Sequence Architecture, Seq2Seq)를 포함하는 딥러닝 접근법(Deep Learning Approaches)은 여러 변수와 과거 시간 구간을 포함하는 금융 관측값(Financial Observations)을 처리할 수 있다. 이러한 모델은 시장 지표(Market Indicators), 거래 활동(Trading Activity), 거시경제 상황(Macroeconomic Conditions) 사이의 비선형 관계(Nonlinear Relationships)를 포착할 수 있다. 그러나 과거 관계가 빠르게 변화할 수 있고 예측 패턴이 미래 시장 조건에서 지속되지 않을 수 있기 때문에 금융 예측(Financial Forecasting)은 여전히 어려운 과제로 남아 있다.

금융 이상 탐지(Financial Anomaly Detection)는 비정상적인 거래(Unusual Transactions), 예상하지 못한 가격 변동(Unexpected Price Movements), 비정상 거래량(Abnormal Trading Volumes), 확립된 시장 행동으로부터의 편차를 식별한다. 통계적 임계값(Statistical Thresholds), 재구성 기반 모델(Reconstruction-Based Models), 예측 오차 기반 방법(Forecast Error Methods)은 의심스러운 패턴(Suspicious Patterns)의 식별을 지원할 수 있다. 이러한 탐지 메커니즘(Detection Mechanisms)은 불필요한 경보를 줄이기 위해 잠재적으로 중요한 이상 현상을 일반적인 시장 변동성(Market Volatility)으로부터 구분해야 한다.

신뢰성 있는 금융 시계열 평가(Financial Time Series Evaluation)를 위해서는 시간 순서 기반 검증(Chronological Validation), 현실적인 거래 비용 가정(Transaction Cost Assumptions), 미래 정보 누출(Future Information Leakage)의 엄격한 방지가 필요하다. 평균 절대 오차(Mean Absolute Error, MAE)와 평균 제곱근 오차(Root Mean Squared Error, RMSE)와 같은 예측 지표는 예측 오차를 정량화할 수 있으며, 위험 조정 성과 지표(Risk-Adjusted Performance Measures)는 예측값이 금융 의사결정(Financial Decisions)을 지원하는 경우 추가적인 정보를 제공한다. 과거 예측 정확도(Historical Forecasting Accuracy)만으로 미래 수익성(Future Profitability)이나 운영 효과성(Operational Effectiveness)이 보장되지는 않는다.

스마트 시티 응용(Smart City Applications)은 교통 네트워크(Transportation Networks), 에너지 인프라(Energy Infrastructure), 환경 모니터링 시스템(Environmental Monitoring Systems), 공공시설(Public Facilities)에서 생성되는 광범위한 시계열 데이터를 포함한다. 이러한 관측값은 인구 활동(Population Activities), 인프라 활용률(Infrastructure Utilization), 자원 소비(Resource Consumption), 환경 조건(Environmental Conditions)에 관한 정보를 제공한다. 시계열 모델링은 도시 관리 시스템(Municipal Systems)이 수요를 예측하고 인프라 운영(Infrastructure Operations)을 더욱 효과적으로 조정할 수 있도록 한다.

교통 예측(Traffic Forecasting)은 과거 차량 통행량(Vehicle Counts), 주행 속도(Travel Speeds), 교통 혼잡 수준(Congestion Levels), 도로 점유율 측정값(Road Occupancy Measurements)을 분석하여 미래 교통 상황을 추정하는 중요한 스마트 시티 응용 분야이다. 시차 특징(Lag Features), 이동 통계량(Rolling Statistics), 달력 변수(Calendar Variables), 기상 정보(Weather Information)는 반복적인 교통 패턴(Recurring Traffic Patterns)과 교통 수요에 대한 외부 영향을 표현함으로써 예측 성능을 향상시킬 수 있다.

도시 에너지 관리(Urban Energy Management)는 전력 소비량(Electricity Consumption), 재생에너지 발전량(Renewable Energy Generation), 최대 수요 조건(Peak Demand Conditions)을 예측하기 위해 시계열 예측에 의존한다. 고전적 통계 모델은 반복적인 소비 패턴(Recurring Consumption Patterns)을 표현할 수 있으며, 딥러닝 모델은 기상 조건, 건물 점유 상태(Building Occupancy), 운영 일정(Operational Schedules)을 포함하는 복잡한 관계를 포착할 수 있다. 정확한 예측은 자원 할당(Resource Allocation), 수요 반응(Demand Response), 인프라 계획(Infrastructure Planning)을 지원한다.

환경 모니터링 시스템(Environmental Monitoring Systems)은 대기질(Air Quality), 온도(Temperature), 습도(Humidity), 강수량(Precipitation), 기타 물리적 조건과 관련된 관측값을 지속적으로 수집한다. 시계열 모델은 새롭게 발생하는 환경 변화(Environmental Changes)를 식별하고 미래 오염물질 농도(Pollution Concentrations)를 추정할 수 있다. 이상 탐지 방법은 비정상적인 환경 사건(Environmental Events)을 센서 오작동(Sensor Malfunctions)으로부터 구분할 수도 있지만, 근본 원인(Underlying Causes)을 판단하기 위해서는 추가적인 맥락 정보(Contextual Information)가 필요할 수 있다.

스마트 시티 예측 시스템(Smart City Forecasting Systems)은 서로 다른 샘플링 주파수(Sampling Frequencies)로 동작하는 지리적으로 분산된 센서(Geographically Distributed Sensors)의 관측값을 빈번하게 통합한다. 시간적 동기화(Temporal Synchronization), 결측 데이터 처리(Missing Data Handling), 공간적 관계(Spatial Relationships)는 중요한 고려사항이 된다. 시간적 모델(Temporal Models)과 공간적 표현(Spatial Representations)을 결합하는 하이브리드 구조(Hybrid Architectures)는 인접 지역(Neighboring Locations), 교통 통로(Transportation Corridors), 상호 연결된 인프라 구성 요소(Interconnected Infrastructure Components) 사이의 상호작용을 포착할 수 있다.

예지 보전(Predictive Maintenance)은 시계열 모델링의 가장 중요한 산업 응용 분야 중 하나이다. 제조 장비(Manufacturing Equipment), 회전 기계(Rotating Machinery), 펌프(Pumps), 압축기(Compressors), 자동화 생산 시스템(Automated Production Systems)은 운영 상태(Operational Condition)를 반영하는 센서 관측값을 지속적으로 생성한다. 이러한 관측값을 분석하면 고정된 유지보수 주기(Fixed Maintenance Intervals)에만 의존하는 대신 추정된 장비 건전성(Estimated Equipment Health)에 따라 유지보수 활동(Maintenance Activities)의 일정을 수립할 수 있다.

산업용 장비 모니터링(Industrial Equipment Monitoring)은 일반적으로 진동(Vibration), 온도(Temperature), 압력(Pressure), 회전 속도(Rotational Speed), 전류(Electrical Current), 음향 신호(Acoustic Signals), 윤활유 상태 측정값(Lubricant Condition Measurements)을 포함한다. 이러한 변수는 장비가 열화됨에 따라 점진적인 변화(Gradual Changes)를 나타내거나 결함이 발생할 때 급격한 편차(Abrupt Deviations)를 나타낼 수 있다. 다변량 시계열 모델(Multivariate Time Series Models)은 이러한 측정값 사이의 관계를 포착하고 비정상 운영 조건(Abnormal Operating Conditions)과 관련된 패턴을 식별할 수 있다.

특징 공학(Feature Engineering)은 원시 센서 측정값(Raw Sensor Measurements)이 열화 패턴(Degradation Patterns)을 직접적으로 드러내지 못할 수 있기 때문에 예지 보전에서 중요한 역할을 수행한다. 시차 특징(Lag Features), 이동평균(Rolling Mean), 이동 표준편차(Rolling Standard Deviation), 신호 에너지(Signal Energy), 주파수 영역 특성(Frequency-Domain Characteristics)은 장비 행동에 대한 정보성 있는 표현(Informative Representations)을 제공할 수 있다. 이러한 특징을 운영 변수(Operational Variables)와 결합하면 정상적인 부하 의존적 변화(Load-Dependent Changes)를 잠재적으로 중요한 열화 현상으로부터 구분하는 데 도움이 된다.

장단기 기억 오토인코더(Long Short-Term Memory Autoencoder, LSTM Autoencoder)는 레이블이 지정된 장비 고장 데이터(Labeled Equipment Failure Data)가 제한적인 경우 예지 보전을 위한 유용한 접근법을 제공한다. 정상 운영 행동(Normal Operating Behavior)에 대한 순차적 표현(Sequential Representations)을 학습함으로써 이러한 모델은 증가된 재구성 오차(Reconstruction Errors)를 통해 비정상 패턴을 식별할 수 있다. 예측 오차 기반 방법(Forecast Error Methods)은 예측된 장비 행동과 새롭게 획득한 센서 측정값 사이의 불일치를 탐지함으로써 상호 보완적인 기능을 제공한다.

잔여 유효 수명 추정(Remaining Useful Life Estimation, RUL Estimation)은 장비가 정의된 고장 또는 열화 임계값(Failure or Degradation Threshold)에 도달하기 전에 계속 작동할 수 있는 기간을 추정함으로써 예지 보전을 확장한다. 순환 신경망과 하이브리드 모델(Hybrid Models)은 과거 운영 시퀀스(Historical Operating Sequences)로부터 시간적 열화 패턴(Temporal Degradation Patterns)을 학습할 수 있다. 신뢰성 있는 추정을 위해서는 대표성 있는 열화 데이터(Representative Degradation Data), 적절한 고장 정의(Failure Definitions), 불확실성에 대한 신중한 고려가 필요하다.

예지 보전 시스템(Predictive Maintenance Systems)은 조기 결함 탐지(Early Fault Detection)와 과도한 오경보(Excessive False Alarms) 사이에서 균형을 유지해야 한다. 지나치게 이른 유지보수(Premature Maintenance)는 운영 비용(Operational Costs)과 불필요한 가동 중단(Unnecessary Downtime)을 증가시킬 수 있으며, 지연된 탐지(Delayed Detection)는 장비 손상(Equipment Damage)이나 생산 중단(Production Interruptions)을 초래할 수 있다. 따라서 평가 과정에서는 일반적인 예측 정확도뿐만 아니라 탐지 지연(Detection Delay), 오경보 빈도(False Alarm Frequency), 미탐지 고장(Missed Failures), 유지보수 효과성(Maintenance Effectiveness)을 고려해야 한다.

로봇 원격 측정(Robotics Telemetry)은 피지컬 AI 시스템(Physical AI Systems)에서 특히 중요한 시계열 응용 분야를 나타낸다. 자율 이동 로봇(Autonomous Mobile Robots, AMR), 산업용 매니퓰레이터(Industrial Manipulators), 무인 항공기(Unmanned Aerial Vehicles, UAV), 사족보행 로봇(Quadruped Robots)은 물리적 상태(Physical State)와 운영 환경(Operational Environment)을 설명하는 순차적 관측값을 지속적으로 생성한다. 이러한 관측값은 항법(Navigation), 운동 제어(Motion Control), 시스템 진단(System Diagnostics), 에너지 관리(Energy Management), 자율적 의사결정(Autonomous Decision-Making)을 지원한다.

로봇 원격 측정(Robotic Telemetry)은 일반적으로 관절 위치(Joint Positions), 관절 속도(Joint Velocities), 모터 전류(Motor Currents), 배터리 전압(Battery Voltage), 관성 측정값(Inertial Measurements), 휠 인코더 측정값(Wheel Encoder Readings), 액추에이터 온도(Actuator Temperatures), 위치 추정값(Localization Estimates)을 포함한다. 이러한 측정값은 여러 하위 시스템(Subsystems)으로부터 생성되며 서로 다른 샘플링 주파수로 동작할 수 있다. 정확한 타임스탬프 동기화(Timestamp Synchronization)와 일관된 시간적 정렬(Temporal Alignment)은 로봇 시스템 행동에 대한 신뢰성 있는 표현을 구축하는 데 필수적이다.

상태 추정(State Estimation)은 로봇공학(Robotics)에서 시계열 모델링의 근본적인 응용 분야이다. 칼만 필터(Kalman Filter)와 그 비선형 확장(Nonlinear Extensions)은 과거 상태 추정값(Historical State Estimates)과 새롭게 획득한 센서 측정값을 통합하여 위치(Position), 속도(Velocity), 자세(Orientation), 기타 물리량(Physical Quantities)을 추정한다. 이러한 재귀적 추정 메커니즘(Recursive Estimation Mechanisms)은 개별 센서가 불완전하거나 잡음이 포함된 관측값(Noisy Observations)을 제공하는 경우에도 실시간 로봇 운영(Real-Time Robotic Operation)을 지원한다.

딥러닝 기반 원격 측정 예측(Deep Learning-Based Telemetry Forecasting)은 미래 에너지 소비량(Energy Consumption), 액추에이터 온도(Actuator Temperatures), 운동 궤적(Motion Trajectories), 장비 상태(Equipment Conditions)를 추정할 수 있다. RNN과 LSTM은 변화하는 적재 하중(Payloads), 지형 조건(Terrain Conditions), 운영 명령(Operational Commands)과 관련된 시간적 의존성을 포착할 수 있다. 신경망(Neural Networks)과 물리적 시스템 동역학(Physical System Dynamics)을 결합하는 하이브리드 모델은 예측된 행동과 알려진 기계적 제약조건(Mechanical Constraints) 사이의 일관성을 더욱 향상시킬 수 있다.

로봇 이상 탐지(Robotic Anomaly Detection)는 예상하지 못한 모터 부하(Unexpected Motor Loads), 액추에이터 열화(Actuator Degradation), 센서 불일치(Sensor Inconsistencies), 위치 추정 실패(Localization Failures), 비정상적인 배터리 행동(Abnormal Battery Behavior)의 식별을 지원한다. 통계적 모니터링(Statistical Monitoring)은 계산 효율성이 높은 탐지 메커니즘을 제공하며, LSTM 오토인코더와 예측 오차 기반 방법은 더욱 복잡한 시간적 이상 현상(Temporal Abnormalities)을 식별할 수 있다. 탐지 결과(Detection Outputs)는 진단 절차(Diagnostic Procedures), 유지보수 의사결정(Maintenance Decisions), 독립적으로 검증된 안전 메커니즘(Independently Validated Safety Mechanisms)에 필요한 정보를 제공할 수 있다.

시계열 모델의 산업적 배포(Industrial Deployment)는 지속적인 모니터링(Continuous Monitoring), 주기적 검증(Periodic Validation), 변화하는 운영 조건에 대한 적응(Adaptation)을 필요로 한다. 금융 시스템은 변화하는 시장 행동에 대응해야 하며, 스마트 시티는 변화하는 인프라 수요(Infrastructure Demand)를 수용해야 하고, 예지 보전 시스템은 장비 노후화(Equipment Aging)를 고려해야 하며, 로봇 플랫폼은 동적인 물리적 환경(Dynamic Physical Environments)에 대응해야 한다. 이러한 모든 도메인에서 시계열 모델링은 예측 지능(Predictive Intelligence), 운영 신뢰성(Operational Reliability), 적응형 피지컬 AI 시스템(Adaptive Physical AI Systems)을 구축하기 위한 기반을 제공한다.
