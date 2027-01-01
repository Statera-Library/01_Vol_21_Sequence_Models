**Volume 21. Sequence Model**

# 01. Sequential Data

## 01.00 Overview of Sequential Data

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

순차 데이터(Sequential Data)는 인공지능(Artificial Intelligence)과 기계학습(Machine Learning)에서 정보가 의미 있는 순서에 따라 구성되는 기본적인 데이터 유형이다. 개별 표본(Sample)을 독립적인 관측값으로 취급할 수 있는 일반적인 데이터셋(Dataset)과 달리, 순차 데이터셋(Sequential Dataset)은 연속적인 요소 사이의 관계를 포함한다. 특정 관측값(Observation)의 해석은 이전 사건, 주변 문맥(Context), 그리고 기반 시스템의 시간적 변화에 의존하는 경우가 많다.

순차 데이터의 핵심적인 특징은 순서 의존성(Order Dependency)이다. 요소의 배열을 변경하면 시퀀스(Sequence)의 의미, 구조 또는 정보 가치가 크게 달라질 수 있다. 자연어(Natural Language)에서는 단어의 순서를 변경하면 문장의 의미가 달라질 수 있으며, 센서 측정값(Sensor Measurement)의 순서를 변경하면 기계적 고장(Mechanical Failure)의 진행 과정이 가려질 수 있다. 따라서 정확한 표현(Representation)과 신뢰할 수 있는 학습을 위해서는 순차적 관계(Sequential Relationship)를 보존하는 것이 필수적이다.

순차 데이터는 일반적으로 시간(Time) 또는 위치(Position)를 기준으로 인덱싱(Indexing)된 순서 있는 관측값의 집합으로 표현된다. 각각의 관측값은 단일 수치(Numerical Value), 다차원 특징 벡터(Multidimensional Feature Vector), 이산 기호(Discrete Symbol) 또는 이미지(Image)와 같은 복잡한 구조로 구성될 수 있다. 시퀀스 길이(Sequence Length)는 응용 분야, 데이터 획득 과정(Data Acquisition Process), 관측 대상 현상의 특성에 따라 고정 길이(Fixed Length) 또는 가변 길이(Variable Length)를 가질 수 있다.

시계열 데이터(Time Series Data)는 가장 널리 사용되는 순차 데이터 유형 중 하나이다. 시계열 데이터는 일정하거나 불규칙한 시간 간격으로 연속적인 시점에서 수집된 관측값으로 구성된다. 대표적인 사례로는 금융 거래(Financial Transaction), 환경 측정값(Environmental Measurement), 에너지 소비 기록(Energy Consumption Record), 산업 장비의 온도 및 생산 통계(Production Statistics)가 있다. 시계열 분석(Time Series Analysis)은 시간적 패턴(Temporal Pattern)을 식별하고 미래 값을 추정하며 비정상적인 동작을 탐지하는 것을 목표로 한다.

텍스트 데이터(Text Data)는 순차 정보(Sequential Information)의 또 다른 중요한 유형이다. 단어(Word), 문자(Character), 하위 단어 토큰(Subword Token)은 문법적 관계(Grammatical Relationship), 의미론적 정보(Semantic Meaning), 문맥적 의존성(Contextual Dependency)을 표현하는 순서 있는 구조를 형성한다. 텍스트를 이해하기 위해서는 개별 언어 요소를 식별하는 것만으로는 충분하지 않으며, 주변 요소와의 관계를 함께 고려해야 한다. 이러한 특성은 현대 자연어 처리(Natural Language Processing, NLP)의 기반을 형성한다.

오디오 및 음성 신호(Audio and Speech Signal)는 시간에 따른 음향 정보(Acoustic Information)의 변화를 나타내므로 본질적으로 순차적이다. 음성 인식 시스템(Speech Recognition System)은 음향 프레임(Acoustic Frame), 음소 구조(Phonetic Structure), 언어적 패턴(Linguistic Pattern) 사이의 관계를 식별해야 한다. 오디오 처리(Audio Processing) 응용 분야 역시 리듬(Rhythm), 주파수 전이(Frequency Transition), 신호 지속 시간(Signal Duration)과 같은 시간적 특성에 의존한다. 효과적인 표현 방법은 이러한 동적인 음향 구조를 구분하는 데 필요한 정보를 보존해야 한다.

비디오 시퀀스(Video Sequence)는 순차 모델링(Sequence Modeling)을 공간적 영역(Spatial Domain)과 시간적 영역(Temporal Domain)으로 동시에 확장한다. 각각의 비디오 프레임(Video Frame)은 공간 정보를 포함하며, 연속적인 프레임 사이의 관계는 움직임(Motion), 객체 상호작용(Object Interaction), 환경 변화(Environmental Change)를 나타낸다. 행동 인식(Action Recognition), 자율 주행(Autonomous Navigation), 객체 추적(Object Tracking), 산업 모니터링(Industrial Monitoring)과 같은 응용 분야에서는 동적인 장면을 이해하기 위해 시각적 표현(Visual Representation)과 시간적 의존성을 통합하는 모델이 필요하다.

센서 및 로봇 데이터(Sensor and Robot Data)는 물리적 인공지능(Physical AI)과 자율 시스템(Autonomous System)에서 특히 중요하다. 카메라(Camera), 라이다(LiDAR), 관성 측정 장치(Inertial Measurement Unit, IMU), 엔코더(Encoder), 힘 센서(Force Sensor)는 기계와 환경의 변화하는 상태를 나타내는 관측값을 지속적으로 생성한다. 순차 분석(Sequential Analysis)은 지능형 시스템(Intelligent System)이 움직임을 추정하고, 운영 패턴을 인식하며, 환경 변화를 예측하고, 인지-행동 루프(Perception-Action Loop) 내에서 적응형 의사결정(Adaptive Decision-Making)을 수행하도록 지원한다.

순차 데이터 분석의 핵심 개념 중 하나는 시간적 의존성(Temporal Dependency)이다. 특정 시간 단계(Time Step)의 관측값은 이전 시간 단계의 관측값과 통계적 또는 기능적으로 연관될 수 있다. 단기 의존성(Short-Term Dependency)은 서로 가까운 요소 사이의 관계를 나타내며, 장기 의존성(Long-Term Dependency)은 상당한 간격으로 분리된 정보 사이의 관계를 의미한다. 이러한 두 가지 의존성을 모두 포착하는 능력은 순차 모델링 아키텍처(Sequence Modeling Architecture)의 효과에 큰 영향을 미친다.

순차 데이터 표현(Sequential Data Representation)은 원시 관측값(Raw Observation)을 기계학습에 적합한 계산 구조(Computational Structure)로 변환하는 방법을 결정한다. 수치 측정값(Numerical Measurement)은 특징 벡터(Feature Vector)로 직접 표현할 수 있지만, 텍스트와 기타 기호 정보(Symbolic Information)는 수치 표현(Numerical Representation)으로 변환해야 한다. 표현 과정에서는 요소 사이의 중요한 관계를 보존하는 동시에 선택된 학습 아키텍처(Learning Architecture)와 호환되는 입력 구조(Input Structure)를 생성해야 한다.

토큰화(Tokenization)는 순차 정보를 의미 있는 계산 단위(Computational Unit)로 분할하는 과정이다. 자연어 처리에서 이러한 단위는 문자, 단어 또는 하위 단어로 구성될 수 있다. 유사한 원리는 오디오 구간(Audio Segment), 시각적 패치(Visual Patch), 이산화된 센서 관측값(Discretized Sensor Observation)에도 적용할 수 있다. 토큰화 방법의 선택은 시퀀스 길이, 어휘 크기(Vocabulary Size), 계산 요구사항(Computational Requirement), 그리고 다양한 관측값에 걸쳐 의미 있는 패턴을 인식하는 모델의 능력에 영향을 미친다.

임베딩 방법(Embedding Method)은 이산적인 시퀀스 요소를 연속적인 수치 벡터(Continuous Numerical Vector)로 변환한다. 이러한 표현은 기계학습 모델이 요소 사이의 의미론적 유사성(Semantic Similarity), 문맥적 유사성(Contextual Similarity), 기능적 유사성(Functional Similarity)을 기반으로 관계를 학습할 수 있도록 한다. 임베딩(Embedding)은 사전에 정의된 표현을 사용하여 초기화하거나 학습 과정에서 직접 학습할 수 있다. 임베딩의 효과는 학습 데이터(Training Data)의 품질, 학습 목표(Learning Objective), 표현 용량(Representational Capacity)에 따라 달라진다.

위치 인코딩(Positional Encoding)은 시퀀스 내부 요소의 위치 또는 상대적인 배열에 관한 정보를 제공한다. 순환 아키텍처(Recurrent Architecture)는 연속적인 상태 전이(State Transition)를 통해 순서 정보를 반영하는 반면, 어텐션(Attention) 기반 아키텍처는 일반적으로 위치 관계(Positional Relationship)를 표현하기 위한 명시적인 메커니즘(Mechanism)을 필요로 한다. 정확한 위치 정보(Positional Information)는 동일한 요소가 서로 다른 순서로 배열된 시퀀스를 구분하고, 멀리 떨어진 위치 사이의 관계를 해석할 수 있도록 한다.

특징 공학(Feature Engineering)은 순차 관측값에서 의미 있는 특성을 추출함으로써 학습된 표현(Learned Representation)을 보완한다. 지연 측정값(Lagged Measurement), 이동 평균(Rolling Average), 변화율(Rate of Change), 주파수 성분(Frequency Component), 통계적 요약(Statistical Summary)은 시간적 동작에 관한 유용한 정보를 제공할 수 있다. 도메인 특화 특징(Domain-Specific Feature)은 산업 응용 분야에서 특히 중요하며, 물리적 지식(Physical Knowledge)과 운영 제약조건(Operational Constraint)을 활용하여 모델의 효율성(Efficiency), 해석 가능성(Interpretability), 일반화 성능(Generalization)을 향상시킬 수 있다.

데이터 전처리(Data Preprocessing)는 순차 기계학습 파이프라인(Sequential Machine Learning Pipeline)의 핵심 단계이다. 실제 환경에서 수집되는 시퀀스에는 결측 관측값(Missing Observation), 일관되지 않은 샘플링 간격(Sampling Interval), 측정 오차(Measurement Error), 가변적인 시퀀스 길이가 포함되는 경우가 많다. 이러한 불규칙성은 학습 안정성(Training Stability)을 저하시키고 잘못된 패턴을 유발할 수 있다. 효과적인 전처리는 후속 학습 작업(Downstream Learning Task)에 필요한 시간적 관계와 문맥 정보를 보존하면서 일관된 데이터 구조를 확립한다.

패딩(Padding)과 마스킹(Masking)은 서로 다른 길이의 시퀀스를 동일한 계산 배치(Computational Batch)에서 처리할 때 일반적으로 사용된다. 패딩은 지정된 값을 사용하여 짧은 시퀀스를 공통 길이로 확장하는 방법이며, 마스킹은 관련 모델 연산이나 손실 계산(Loss Calculation)에 기여하지 않아야 하는 위치를 식별하는 방법이다. 이러한 기법은 인위적으로 추가된 패딩 요소가 학습된 순차적 관계를 왜곡하지 않도록 하면서 효율적인 배치 처리(Batch Processing)를 지원한다.

윈도잉(Windowing)과 슬라이딩 윈도우(Sliding Window) 기법은 긴 시퀀스를 학습 및 추론(Inference)에 적합한 작은 구간으로 분할한다. 윈도우(Window)는 모델이 활용할 수 있는 과거 정보의 범위를 정의하며, 이동 간격(Sliding Interval)은 연속적인 표본이 구성되는 방식을 결정한다. 윈도우 크기(Window Size)와 스트라이드(Stride)는 시간적 범위(Temporal Coverage), 표본 다양성(Sample Diversity), 계산 효율성(Computational Efficiency), 그리고 다양한 시간 척도(Time Scale)에서 의존성을 포착하는 능력에 영향을 미친다.

정규화(Normalization)는 수치형 시퀀스 특징을 적절한 척도로 변환하여 최적화 안정성(Optimization Stability)을 향상시키고 측정 범위 사이의 불필요한 차이를 줄이는 과정이다. 표준화(Standardization)와 최소-최대 스케일링(Min-Max Scaling)은 연속적인 센서 측정값과 시계열 변수(Time Series Variable)에 자주 적용된다. 미래 관측값이 모델 개발 및 평가 과정에 유입되어 정보 누출(Information Leakage)을 발생시키는 것을 방지하기 위해 정규화 매개변수(Normalization Parameter)는 학습 데이터에서 추정해야 한다.

잡음 필터링(Noise Filtering)은 의미 있는 순차적 패턴을 가릴 수 있는 불필요한 변동을 감소시키는 과정이다. 이동 평균(Moving Average), 중앙값 필터(Median Filter), 저역 통과 필터(Low-Pass Filter), 기타 신호 처리(Signal Processing) 기법은 측정값의 일관성을 향상시킬 수 있다. 그러나 과도한 필터링은 중요한 과도 현상(Transient Event)을 제거하거나 지연(Delay)을 발생시킬 수 있다. 따라서 전처리 전략(Preprocessing Strategy)은 특히 실시간 응용 분야(Real-Time Application)에서 잡음 감소와 유의미한 변화의 보존 사이에 균형을 유지해야 한다.

순차 데이터의 통계적 특성(Statistical Property)을 이해하는 것은 적절한 모델링 전략(Modeling Strategy)을 선택하기 위한 기본적인 요소이다. 정상성(Stationarity)은 관련 통계적 특성이 시간에 따라 안정적으로 유지되는지를 나타낸다. 약한 정상 과정(Weakly Stationary Process)에서는 평균(Mean)과 분산(Variance)이 일정하게 유지되며, 공분산(Covariance)은 관측값의 절대적인 위치가 아니라 관측값 사이의 간격에 의존한다. 많은 전통적인 시계열 분석 방법(Classical Time Series Method)은 이러한 가정을 기반으로 한다.

자기상관(Autocorrelation)은 서로 다른 시간적 오프셋(Temporal Offset)에서 동일한 변수의 관측값 사이에 존재하는 통계적 관계를 측정한다. 강한 자기상관은 과거 측정값이 이후 관측값에 관한 유용한 정보를 포함할 수 있음을 나타낸다. 자기상관 분석(Autocorrelation Analysis)은 관련 지연 간격(Lag Interval), 반복 패턴(Repeating Pattern), 잠재적인 시간적 의존성을 식별하는 데 도움을 준다. 그러나 통계적 상관관계(Statistical Correlation)만으로 사건 사이의 인과관계(Causal Relationship)를 확립할 수는 없다.

계절성(Seasonality)은 시간별, 일별, 주별 또는 연간 주기와 같이 식별 가능한 기간과 관련된 반복 패턴을 의미한다. 전력 수요(Electricity Demand), 교통 활동(Transportation Activity), 제조 일정(Manufacturing Schedule), 환경 측정값은 계절적 동작(Seasonal Behavior)을 나타내는 경우가 많다. 이러한 패턴을 인식하면 모델이 예상되는 주기적 변동(Periodic Variation)과 예상하지 못한 변화를 구분할 수 있으며, 이를 통해 예측 정확도(Forecasting Accuracy)와 이상 탐지 시스템(Anomaly Detection System)의 신뢰성을 향상시킬 수 있다.

추세 분석(Trend Analysis)은 장기간에 걸쳐 나타나는 순차 관측값의 기반 동작에 대한 지속적인 변화에 초점을 맞춘다. 온도의 지속적인 상승, 장비 성능의 저하, 고객 수요의 점진적인 변화는 시간적 추세(Temporal Trend)의 대표적인 사례이다. 추세를 계절적 성분(Seasonal Component) 및 단기 변동(Short-Term Fluctuation)과 분리하면 의미 있는 시스템 동역학(System Dynamics)을 파악할 수 있으며, 더욱 신뢰할 수 있는 예측(Forecasting), 모니터링(Monitoring), 운영 계획(Operational Planning)을 지원할 수 있다.

순차 데이터는 데이터셋 구축(Dataset Construction)과 평가(Evaluation) 과정에서 고유한 문제를 발생시킨다. 시간적으로 연관된 관측값을 무작위로 분할하면 미래 정보 또는 중첩된 시퀀스 구간(Overlapping Sequence Segment)이 학습 데이터셋에 포함될 수 있다. 시간순 분할(Chronological Splitting)과 신중하게 설계된 검증 절차(Validation Procedure)는 이러한 정보 누출을 방지하는 데 도움을 준다. 평가 과정은 실제 배포 조건(Deployment Condition)에서 예측이 생성되는 시점에 실질적으로 이용할 수 있는 정보를 반영해야 한다.

순차 모델링은 입력(Input)과 출력(Output) 사이의 관계에 따라 다양한 학습 구성(Learning Configuration)을 지원한다. 모델은 전체 시퀀스를 하나의 분류 결과(Classification Result)로 변환하거나, 초기 표현(Initial Representation)으로부터 여러 출력을 생성하거나, 하나의 시퀀스를 다른 시퀀스로 매핑(Mapping)할 수 있다. 이러한 구성은 감성 분류(Sentiment Classification), 활동 인식(Activity Recognition)부터 기계 번역(Machine Translation), 미래 예측(Forecasting), 자율 제어(Autonomous Control)에 이르기까지 다양한 응용 분야를 지원한다.

순환 신경망(Recurrent Neural Network, RNN)은 관측값이 처리됨에 따라 변화하는 은닉 상태(Hidden State)를 통해 순차적 관계를 학습하는 기본적인 접근법을 제공한다. 장단기 기억 신경망(Long Short-Term Memory, LSTM)과 게이트 순환 유닛(Gated Recurrent Unit, GRU) 아키텍처는 정보의 유지(Information Retention)와 갱신(Updating)을 조절하는 게이팅 메커니즘(Gating Mechanism)을 통해 이러한 원리를 확장한다. 시퀀스-투-시퀀스(Sequence-to-Sequence, Seq2Seq) 아키텍처는 서로 다른 길이를 가질 수 있는 입력 시퀀스(Input Sequence)와 출력 시퀀스(Output Sequence) 사이의 변환을 가능하게 한다.

전통적인 순환 아키텍처는 효과적인 학습 능력에도 불구하고 장기 기억(Long-Term Memory), 순차적 연산(Sequential Computation), 제한적인 병렬화(Parallelization)와 관련된 문제에 직면한다. 이러한 한계는 시간적 합성곱 신경망(Temporal Convolutional Network, TCN), 메모리 증강 신경망(Memory-Augmented Network), 어텐션 기반 아키텍처(Attention-Based Architecture)와 같은 대안적인 접근법의 발전을 촉진하였다. 순차 데이터의 특성을 이해하는 것은 이러한 모델링 접근법의 장점과 한계를 평가하기 위한 개념적 기반(Conceptual Foundation)을 제공한다.

실제 공학적 환경(Engineering Environment)에서 순차 학습(Sequential Learning)은 오프라인 모델 학습(Offline Model Training)을 넘어서는 영역으로 확장된다. 스트리밍 데이터 획득(Streaming Data Acquisition), 시간적 동기화(Temporal Synchronization), 추론 지연시간(Inference Latency), 메모리 관리(Memory Management), 계산 효율성은 운영 성능(Operational Performance)에 직접적인 영향을 미친다. 엣지 인공지능 시스템(Edge AI System)은 엄격한 자원 제약조건(Resource Constraint)에서 연속적인 관측값을 처리하면서도 신뢰할 수 있는 예측과 적시 의사결정(Timely Decision-Making)에 필요한 충분한 과거 문맥(Historical Context)을 유지해야 한다.

궁극적으로 순차 데이터는 시간 또는 순서가 있는 위치에 따라 변화하는 프로세스를 이해하기 위한 계산적 기반(Computational Foundation)을 제공한다. 순차 데이터를 효과적으로 활용하기 위해서는 시퀀스 유형(Sequence Type), 표현 방법(Representation Method), 전처리 기법(Preprocessing Technique), 통계적 특성, 시간적 의존성에 대한 통합적인 이해가 필요하다. 이러한 원리는 순환 아키텍처, 고급 순차 모델링(Advanced Sequence Modeling), 시계열 분석, 그리고 동적인 환경(Dynamic Environment)을 해석할 수 있는 지능형 시스템을 구축하기 위한 기반을 확립한다.

## 01.01 Types of Sequences

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

순차 데이터(Sequential Data)는 관측값(Observation)의 순서가 의미와 해석을 결정하는 데 핵심적인 역할을 하는 광범위한 정보 구조(Information Structure)를 포함한다. 다양한 시퀀스 유형(Sequence Type)은 공통적인 특성을 공유하지만, 기반 데이터 구조(Data Structure), 샘플링 메커니즘(Sampling Mechanism), 시간적 의존성(Temporal Dependency), 계산 요구사항(Computational Requirement)에서 차이를 보인다. 이러한 차이를 이해하는 것은 적절한 표현 방법(Representation Method)과 학습 아키텍처(Learning Architecture)를 선택하는 데 필수적이다.

시계열 데이터(Time Series Data)는 연속적인 시점에서 수집된 관측값으로 구성된다. 이러한 관측값은 시간별 온도 측정값과 같이 일정한 간격으로 기록되거나, 금융 거래(Financial Transaction) 및 장비 유지보수 이벤트(Equipment Maintenance Event)와 같이 불규칙한 간격으로 기록될 수 있다. 시계열 데이터의 주요 특징은 관측값 사이의 시간적 관계(Temporal Relationship)가 기반 시스템의 동작(Behavior)과 변화 과정(Evolution)에 관한 정보를 제공한다는 것이다.

시계열은 단변량 시퀀스(Univariate Sequence)와 다변량 시퀀스(Multivariate Sequence)로 구분할 수 있다. 단변량 시계열(Univariate Time Series)은 대기 온도(Atmospheric Temperature) 또는 전력 소비량(Electrical Power Consumption)과 같이 단일 측정 변수로 구성된다. 다변량 시계열(Multivariate Time Series)은 산업 장비의 온도, 압력, 진동, 회전 속도와 같이 시간에 따라 관측되는 여러 변수를 포함한다. 다변량 모델링(Multivariate Modeling)은 시간적 의존성과 서로 다른 변수 사이의 관계를 모두 포착해야 한다.

시계열 데이터의 통계적 특성(Statistical Characteristic)에는 일반적으로 추세(Trend), 계절성(Seasonality), 자기상관(Autocorrelation), 무작위 변동(Random Fluctuation)이 포함된다. 추세는 장기간에 걸쳐 지속되는 변화를 나타내며, 계절성은 식별 가능한 주기와 관련된 반복 패턴(Recurring Pattern)을 의미한다. 자기상관은 시간적 간격으로 분리된 관측값 사이의 관계를 나타낸다. 이러한 특성을 이해하면 의미 있는 시스템 동작을 측정 잡음(Measurement Noise) 및 예상하지 못한 외란(Disturbance)과 구분할 수 있다.

시계열 모델링(Time Series Modeling)은 수요 예측(Demand Forecasting), 예지 보전(Predictive Maintenance), 환경 모니터링(Environmental Monitoring), 금융 분석(Financial Analysis)과 같은 응용 분야를 지원한다. 자기회귀 모델(Autoregressive Model)과 자기회귀 누적 이동평균 모델(Autoregressive Integrated Moving Average, ARIMA)을 포함하는 전통적인 통계적 방법은 구조화된 시간적 패턴에 대한 해석 가능한 접근법을 제공한다. 순환 신경망(Recurrent Neural Network, RNN), 장단기 기억 신경망(Long Short-Term Memory, LSTM), 시간적 합성곱 신경망(Temporal Convolutional Network, TCN)과 같은 딥러닝 아키텍처(Deep Learning Architecture)는 더욱 복잡한 비선형 의존성(Nonlinear Dependency)을 포착할 수 있다.

텍스트 데이터(Text Data)는 문자(Character), 단어(Word), 하위 단어 토큰(Subword Token)과 같이 순서가 있는 언어적 요소를 통해 순차 정보(Sequential Information)를 표현한다. 일반적인 수치형 시계열(Numerical Time Series)과 달리 텍스트 시퀀스(Text Sequence)는 일반적으로 명시적인 물리적 타임스탬프(Physical Timestamp)를 필요로 하지 않는다. 텍스트의 순서는 언어적 구조(Linguistic Structure)와 의미론적 관계(Semantic Relationship)에 의해 결정된다. 개별 단어의 의미는 주변 단어, 문법적 구성(Grammatical Organization), 더욱 광범위한 문맥 정보(Contextual Information)에 의존하는 경우가 많다.

텍스트 시퀀스는 여러 표현 수준(Representation Level)에 걸쳐 계층적 관계(Hierarchical Relationship)를 나타낸다. 문자는 단어를 구성하고, 단어는 구문(Phrase)을 구성하며, 구문은 문장(Sentence)을 구성하고, 문장은 문서(Document)를 구성한다. 의존성은 인접한 단어 사이에서 발생하거나 상당한 분량의 텍스트로 분리된 요소 사이에서 발생할 수 있다. 효과적인 자연어 처리 시스템(Natural Language Processing System, NLP System)은 언어적 의미를 이해하고 일관성 있는 출력(Coherent Output)을 생성하기 위해 이러한 지역적 관계(Local Relationship)와 전역적 관계(Global Relationship)를 모두 포착해야 한다.

신경망(Neural Network)은 수치 표현(Numerical Representation)을 기반으로 동작하기 때문에 텍스트 시퀀스를 계산에 적합한 형식으로 변환해야 한다. 토큰화(Tokenization)는 원시 텍스트(Raw Text)를 이산적인 단위(Discrete Unit)로 분할하며, 임베딩 방법(Embedding Method)은 이러한 단위를 연속적인 수치 벡터(Continuous Numerical Vector)로 변환한다. 위치 정보(Positional Information)는 토큰의 배열을 보존한다. 이러한 표현 기법(Representation Technique)은 모델이 텍스트 데이터셋(Text Dataset)으로부터 문법적 패턴(Grammatical Pattern), 의미론적 유사성(Semantic Similarity), 문맥적 관계(Contextual Relationship)를 학습할 수 있도록 한다.

텍스트 시퀀스 모델링(Text Sequence Modeling)은 감성 분석(Sentiment Analysis), 기계 번역(Machine Translation), 문서 요약(Document Summarization), 개체명 인식(Named Entity Recognition, NER), 대화 생성(Dialogue Generation)을 지원한다. 순환 아키텍처(Recurrent Architecture)는 연속적인 은닉 상태 전이(Hidden State Transition)를 통해 토큰을 처리하며, 시퀀스-투-시퀀스(Sequence-to-Sequence, Seq2Seq) 아키텍처는 입력 시퀀스(Input Sequence)와 출력 시퀀스(Output Sequence) 사이의 변환을 가능하게 한다. 어텐션 기반 아키텍처(Attention-Based Architecture)는 멀리 떨어진 토큰 사이의 관계를 포착하고 더욱 광범위한 언어적 문맥을 처리하기 위한 추가적인 메커니즘을 제공한다.

오디오 및 음성 데이터(Audio and Speech Data)는 시간에 따른 음압(Acoustic Pressure)의 변화를 나타내는 순차 신호(Sequential Signal)로 구성된다. 디지털 오디오(Digital Audio)는 연속적인 음향 신호(Continuous Acoustic Signal)를 이산적인 시간 간격으로 샘플링(Sampling)하여 획득한다. 샘플링 주파수(Sampling Frequency), 양자화 해상도(Quantization Resolution), 신호 지속 시간(Signal Duration), 녹음 조건(Recording Condition)은 생성된 시퀀스의 품질과 계산적 특성에 영향을 미친다. 오디오 신호(Audio Signal)는 시간 영역(Temporal Domain)과 주파수 영역(Frequency Domain)에 걸쳐 분포하는 복잡한 패턴을 포함하는 경우가 많다.

원시 오디오 파형(Raw Audio Waveform)은 초당 수천 개 이상의 수치 관측값을 포함할 수 있으므로 매우 긴 시퀀스를 생성한다. 이러한 관측값을 직접 처리하려면 상당한 계산 자원(Computational Resource)이 필요할 수 있다. 스펙트로그램(Spectrogram), 멜 스펙트로그램(Mel Spectrogram), 멜 주파수 켑스트럼 계수(Mel-Frequency Cepstral Coefficient, MFCC)와 같은 대안적인 표현 방법은 음향 신호를 구조화된 특징(Structured Feature)으로 변환한다. 이러한 특징은 시간적 변화(Temporal Evolution)를 보존하면서 중요한 주파수 특성(Frequency Characteristic)을 드러낸다.

음성 시퀀스(Speech Sequence)는 음향 정보(Acoustic Information), 음성학적 정보(Phonetic Information), 언어적 정보(Linguistic Information), 문맥 정보(Contextual Information)를 포함한다. 개별 음성은 발음(Pronunciation), 발화 속도(Speaking Rate), 화자 특성(Speaker Characteristic), 환경 조건(Environmental Condition)에 따라 크게 달라질 수 있다. 음성 인식 시스템(Speech Recognition System)은 이러한 변동에도 불구하고 의미 있는 언어적 단위를 식별해야 한다. 음향 구간(Acoustic Segment)의 해석은 이전 및 이후의 음성 패턴에 의존하는 경우가 많으므로 시간적 의존성이 특히 중요하다.

오디오 및 음성 시퀀스 모델링(Audio and Speech Sequence Modeling)은 자동 음성 인식(Automatic Speech Recognition, ASR), 화자 식별(Speaker Identification), 음성 합성(Speech Synthesis), 음향 이벤트 탐지(Acoustic Event Detection), 환경음 분류(Environmental Sound Classification)를 지원한다. 순환 신경망과 게이트 기반 순환 아키텍처(Gated Recurrent Architecture)는 역사적으로 음향 특징(Acoustic Feature)을 처리하기 위한 효과적인 메커니즘을 제공해 왔다. 시간적 합성곱 아키텍처(Temporal Convolutional Architecture)와 어텐션 기반 아키텍처는 계산 효율성(Computational Efficiency)을 향상시키고 더욱 광범위한 음향 문맥(Acoustic Context)을 포착할 수 있는 대안적인 접근법을 제공한다.

비디오 시퀀스(Video Sequence)는 시간에 따른 시각적 변화(Visual Change)를 나타내는 순서 있는 이미지 프레임(Image Frame)으로 구성된다. 텍스트 또는 일반적인 수치형 시계열과 달리 각각의 비디오 관측값은 시간적 위치(Temporal Position)뿐만 아니라 상당한 공간 정보(Spatial Information)를 포함한다. 따라서 비디오 이해(Video Understanding)를 위해서는 객체와 환경을 나타내는 공간적 특징(Spatial Feature)을 움직임(Motion), 상호작용(Interaction), 장면 구조(Scene Structure)의 변화를 나타내는 시간적 특징(Temporal Feature)과 통합해야 한다.

비디오 데이터(Video Data)의 시간 해상도(Temporal Resolution)는 주로 프레임 속도(Frame Rate)와 샘플링 전략(Sampling Strategy)에 의해 결정된다. 높은 프레임 속도는 빠른 움직임에 관한 더욱 상세한 정보를 제공하지만 저장 공간 요구사항(Storage Requirement), 처리 비용(Processing Cost), 시퀀스 길이(Sequence Length)를 증가시킨다. 낮은 프레임 속도는 계산 요구량을 감소시키지만 중요한 과도 현상(Transient Event)을 누락할 수 있다. 따라서 적절한 프레임 샘플링(Frame Sampling)은 대상 응용 분야의 동역학적 특성(Dynamic Characteristic)과 시간적 요구사항(Temporal Requirement)을 반영해야 한다.

비디오 시퀀스 표현(Video Sequence Representation)은 원시 이미지 프레임(Raw Image Frame), 공간적 특징 임베딩(Spatial Feature Embedding), 광학 흐름(Optical Flow), 객체 궤적(Object Trajectory), 움직임 기술자(Motion Descriptor)를 활용하여 구성할 수 있다. 합성곱 신경망(Convolutional Neural Network, CNN)은 일반적으로 개별 프레임에서 공간적 특징을 추출하며, 순차 아키텍처(Sequential Architecture)는 이러한 특징을 시간에 걸쳐 통합한다. 3차원 합성곱(Three-Dimensional Convolution)과 비디오 트랜스포머(Video Transformer)는 시각적 시퀀스 내부의 공간적 관계와 시간적 관계를 공동으로 모델링하기 위한 추가적인 메커니즘을 제공한다.

비디오 시퀀스 모델링(Video Sequence Modeling)은 행동 인식(Action Recognition), 객체 추적(Object Tracking), 자율 주행(Autonomous Navigation), 감시(Surveillance), 산업 검사(Industrial Inspection)에 널리 적용된다. 예를 들어 제조 모니터링 시스템(Manufacturing Monitoring System)은 연속적인 프레임을 분석하여 조립 작업(Assembly Operation)이 예상된 절차에 따라 수행되는지를 판단할 수 있다. 단일 이미지 분류(Single-Image Classification)와 달리 비디오 분석(Video Analysis)은 유사한 시각적 요소를 포함하지만 시간적 진행 과정(Temporal Progression)이 서로 다른 활동을 구분할 수 있다.

센서 및 로봇 데이터(Sensor and Robot Data)는 동적인 환경(Dynamic Environment)과 상호작용하는 물리적 장치(Physical Device)에서 생성되는 순차 관측값을 의미한다. 산업용 센서(Industrial Sensor), 카메라(Camera), 라이다 시스템(LiDAR System), 관성 측정 장치(Inertial Measurement Unit, IMU), 관절 엔코더(Joint Encoder), 힘 센서(Force Sensor)는 물리적 조건(Physical Condition)과 시스템 상태(System State)에 관한 정보를 지속적으로 제공한다. 이러한 시퀀스는 물리적 인공지능(Physical AI), 자율 로봇(Autonomous Robot), 지능형 제조 시스템(Intelligent Manufacturing System), 사이버 물리 시스템(Cyber-Physical System, CPS)의 필수적인 정보원을 형성한다.

로봇 시퀀스(Robotic Sequence)는 서로 다른 샘플링 주파수, 측정 차원(Measurement Dimension), 통신 지연(Communication Delay)을 가진 이질적인 데이터 모달리티(Heterogeneous Data Modality)를 결합하는 경우가 많다. 카메라는 초당 30개의 이미지를 생성할 수 있는 반면, 관성 측정 장치는 초당 수백 개의 관측값을 제공할 수 있다. 이러한 데이터 스트림(Data Stream)을 통합하려면 정확한 타임스탬프 기록(Timestamping), 시간적 동기화(Temporal Synchronization), 좌표 정렬(Coordinate Alignment), 결측 또는 지연된 측정값에 대한 적절한 처리가 필요하다.

센서 시퀀스(Sensor Sequence)는 관측 가능한 환경 조건과 내부 기계적 상태(Internal Mechanical State)를 모두 나타낼 수 있다. 온도(Temperature), 진동(Vibration), 전류(Electrical Current), 모터 토크(Motor Torque), 관절 위치(Joint Position), 배터리 전압(Battery Voltage)은 기계 동작에 관한 상호 보완적인 정보를 제공한다. 순차 분석(Sequential Analysis)은 모델이 점진적인 성능 저하(Gradual Degradation), 예상하지 못한 운영 변화(Operational Change), 개별 관측값만으로는 명확하게 파악하기 어려운 제어 명령(Control Command)과 물리적 반응(Physical Response) 사이의 관계를 식별할 수 있도록 한다.

로봇 데이터(Robot Data)는 관측값이 지능형 시스템(Intelligent System) 자체에서 수행하는 행동(Action)의 영향을 받는 경우가 많다는 점에서 일반적인 순차 데이터셋과 차이가 있다. 로봇은 제어 명령을 생성하고, 환경과 상호작용하며, 새로운 센서 관측값을 수신하고, 내부 상태(Internal State)를 갱신한다. 이러한 지속적인 인지-행동 루프(Perception-Action Loop)는 행동 조건부 시퀀스(Action-Conditioned Sequence)를 생성하며, 이는 상태 추정(State Estimation), 궤적 예측(Trajectory Prediction), 강화학습(Reinforcement Learning), 월드 모델링(World Modeling)의 기본적인 요소가 된다.

실시간 처리(Real-Time Processing)는 센서 및 로봇 시퀀스에서 특히 중요하다. 자율 시스템(Autonomous System)은 엄격한 지연시간 제약조건(Latency Constraint) 내에서 유입되는 관측값을 해석하고 적절한 반응을 생성해야 하는 경우가 많다. 엣지 컴퓨팅 플랫폼(Edge Computing Platform)에 배포된 시퀀스 모델(Sequence Model)은 과거 문맥(Historical Context), 예측 정확도(Prediction Accuracy), 메모리 소비량(Memory Consumption), 계산 효율성 사이의 균형을 유지해야 한다. 안전 필수 제어 시스템(Safety-Critical Control System)은 센서 고장(Sensor Failure)과 예상하지 못한 환경 변화에 대한 신뢰할 수 있는 처리 능력도 필요로 한다.

시계열, 텍스트, 오디오, 비디오, 로봇 데이터는 순차적 배열(Sequential Ordering)이라는 기본적인 특성을 공유하지만, 각각의 표현 요구사항(Representation Requirement)은 상당한 차이를 보인다. 텍스트 시퀀스는 일반적으로 이산적인 기호 요소(Discrete Symbolic Element)를 포함하는 반면, 오디오 및 센서 스트림(Sensor Stream)은 연속적인 수치 측정값을 포함하는 경우가 많다. 비디오 시퀀스는 고차원 공간 관측값(High-Dimensional Spatial Observation)을 포함하며, 로봇 데이터셋(Robotic Dataset)은 통합된 시간적 구조(Unified Temporal Structure) 내에서 여러 동기화된 모달리티와 행동 이력(Action History)을 통합할 수 있다.

이러한 시퀀스 유형 사이의 경계가 항상 명확하게 구분되는 것은 아니다. 오디오 파형(Audio Waveform)과 로봇 원격 측정 데이터(Robot Telemetry)는 시계열로 취급할 수 있으며, 비디오와 음성은 이산적인 토큰 시퀀스(Discrete Token Sequence)로 변환할 수 있다. 멀티모달 학습 시스템(Multimodal Learning System)은 텍스트 지시사항(Textual Instruction), 시각적 관측값(Visual Observation), 음향 신호, 센서 측정값을 점차 통합하고 있다. 이러한 통합을 위해서는 모달리티별 정보(Modality-Specific Information)를 보존하면서 서로 다른 순차 데이터 스트림 사이에 의미 있는 관계를 형성하는 표현 방법이 필요하다.

궁극적으로 순차 모델링 기법(Sequence Modeling Technique)의 선택은 데이터의 특성과 응용 분야의 목표(Application Objective)를 반영해야 한다. 시퀀스 길이, 샘플링 주파수, 차원성(Dimensionality), 시간적 의존성, 잡음 특성(Noise Characteristic), 실시간 요구사항(Real-Time Requirement)은 아키텍처 설계 결정(Architectural Decision)에 영향을 미친다. 기본적인 시퀀스 유형을 이해하는 것은 시퀀스 표현(Sequence Representation), 데이터 전처리(Data Preprocessing), 통계 분석(Statistical Analysis), 신뢰할 수 있는 지능형 시스템의 개발을 위한 기반을 확립한다.

## 01.02 Sequence Representation

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

시퀀스 표현(Sequence Representation)은 순서가 있는 관측값(Observation)을 기계학습 모델(Machine Learning Model)이 효과적으로 처리할 수 있는 계산 구조(Computational Structure)로 변환하는 과정이다. 원시 순차 정보(Raw Sequential Information)는 텍스트(Text), 수치 측정값(Numerical Measurement), 음향 신호(Acoustic Signal), 비디오 프레임(Video Frame), 로봇 관측값(Robotic Observation)으로 구성될 수 있다. 원본 모달리티(Original Modality)와 관계없이 효과적인 표현은 시퀀스 요소 사이의 의미 있는 관계를 보존하면서 효율적인 학습(Training)과 추론(Inference)을 지원해야 한다.

시퀀스 표현의 품질은 시간적 의존성(Temporal Dependency), 문맥적 관계(Contextual Relationship), 기반 구조적 패턴(Underlying Structural Pattern)을 포착하는 모델의 능력에 직접적인 영향을 미친다. 부적절한 표현은 중요한 정보를 제거하거나 불필요한 계산 복잡도(Computational Complexity)를 발생시킬 수 있다. 토큰화(Tokenization), 임베딩 방법(Embedding Method), 위치 인코딩(Positional Encoding), 특징 공학(Feature Engineering)은 순차 데이터의 의미 있는 표현을 구축하기 위한 상호 보완적인 메커니즘(Mechanism)을 제공한다.

토큰화(Tokenization)는 순차 정보를 토큰(Token)이라고 하는 이산적인 계산 단위(Discrete Computational Unit)로 분할하는 과정이다. 자연어 처리(Natural Language Processing, NLP)에서 토큰은 문자(Character), 단어(Word), 하위 단어(Subword) 또는 기타 언어적 단위(Linguistic Unit)에 해당할 수 있다. 토큰화 세분성(Tokenization Granularity)의 선택은 정보가 시퀀스 전체에 분포하는 방식을 결정하며, 어휘 크기(Vocabulary Size), 시퀀스 길이(Sequence Length), 계산 요구사항(Computational Requirement), 익숙하지 않은 언어적 표현을 나타내는 능력에 영향을 미친다.

문자 수준 토큰화(Character-Level Tokenization)는 텍스트를 개별 문자의 시퀀스로 표현한다. 이러한 접근법은 상대적으로 작은 어휘 집합(Vocabulary)을 필요로 하며, 각각의 단어에 별도의 식별자(Identifier)를 할당하지 않고도 익숙하지 않은 단어를 표현할 수 있다. 그러나 문자 수준 표현(Character-Level Representation)은 일반적으로 더 긴 시퀀스를 생성하며, 모델이 단어와 구문(Phrase)과 같은 상위 수준의 언어적 구조를 식별하기 전에 문자 사이의 복잡한 관계를 학습하도록 요구한다.

단어 수준 토큰화(Word-Level Tokenization)는 텍스트를 개별 단어 또는 유사한 어휘 단위(Lexical Unit)로 분할한다. 이러한 표현은 상대적으로 직관적인 의미론적 구조(Semantic Structure)를 제공하며, 일반적으로 문자 수준 토큰화보다 짧은 시퀀스를 생성한다. 그러나 대규모 어휘 집합은 메모리 요구사항(Memory Requirement)을 증가시키며, 익숙하지 않은 단어와 형태론적 변형(Morphological Variation)은 어휘 외 단어 문제(Out-of-Vocabulary Problem, OOV Problem)를 발생시킬 수 있다. 이러한 한계는 다국어 응용 분야(Multilingual Application)와 전문 기술 응용 분야(Specialized Technical Application)에서 특히 중요해진다.

하위 단어 토큰화(Subword Tokenization)는 문자 수준 표현과 단어 수준 표현 사이의 절충안을 제공한다. 바이트 쌍 인코딩(Byte Pair Encoding, BPE), 워드피스(WordPiece), 유니그램 토큰화(Unigram Tokenization)와 같은 알고리즘은 단어를 재사용 가능한 언어적 조각(Linguistic Fragment)으로 분할한다. 빈번하게 등장하는 단어는 그대로 유지할 수 있으며, 드물거나 익숙하지 않은 단어는 더 작은 단위로 분해된다. 이러한 접근법은 관리 가능한 시퀀스 길이와 계산 비용(Computational Cost)을 유지하면서 어휘 포괄 범위(Vocabulary Coverage)를 향상시킨다.

토큰화의 원리는 자연어 처리 영역을 넘어 확장된다. 오디오 신호(Audio Signal)는 음향 프레임(Acoustic Frame)으로, 이미지는 시각적 패치(Visual Patch)로, 연속적인 센서 측정값은 이산적인 구간(Discrete Interval) 또는 학습된 코드북 항목(Learned Codebook Entry)으로 변환할 수 있다. 이러한 변환은 이질적인 정보원(Heterogeneous Information Source)을 순서가 있는 계산 단위로 표현할 수 있도록 한다. 그러나 과도한 정보 압축(Information Compression)은 중요한 신호 특성(Signal Characteristic)을 제거할 수 있으므로 이산화(Discretization) 과정은 신중하게 설계해야 한다.

임베딩 방법(Embedding Method)은 이산적인 토큰 또는 기타 시퀀스 요소를 연속적인 수치 벡터(Continuous Numerical Vector)로 변환한다. 단순한 정수 식별자(Integer Identifier)와 달리 임베딩(Embedding)은 요소 사이의 관계를 학습할 수 있는 다차원 표현 공간(Multidimensional Representational Space)을 제공한다. 생성된 벡터는 의미론적 유사성(Semantic Similarity), 기능적 관계(Functional Relationship), 문맥적 패턴(Contextual Pattern), 그리고 학습 시스템의 목표와 관련된 기타 특성을 인코딩(Encoding)할 수 있다.

원-핫 인코딩(One-Hot Encoding)은 각각의 토큰에 하나의 활성 위치(Active Position)를 포함하는 벡터를 할당함으로써 이산적인 시퀀스 요소에 대한 기본적인 표현을 제공한다. 이러한 접근법은 토큰의 정체성(Token Identity)을 보존하지만 서로 다른 토큰 사이의 유사성을 본질적으로 표현하지는 못한다. 대규모 어휘 집합은 고차원 희소 벡터(High-Dimensional Sparse Vector)를 생성하기도 한다. 밀집 임베딩 표현(Dense Embedding Representation)은 이산적인 요소를 저차원 연속 공간(Lower-Dimensional Continuous Space)으로 매핑(Mapping)함으로써 이러한 한계를 해결한다.

학습 가능한 임베딩 계층(Learnable Embedding Layer)은 어휘 항목(Vocabulary Entry) 또는 이산 범주(Discrete Category)와 연결된 학습 가능한 수치 벡터를 유지한다. 모델 학습 과정에서 이러한 벡터는 학습 목표(Learning Objective)에 따라 경사 기반 최적화(Gradient-Based Optimization)를 통해 갱신된다. 예측에 유사한 방식으로 기여하는 토큰은 서로 연관된 표현을 형성할 수 있다. 결과적으로 생성되는 임베딩 공간(Embedding Space)은 수동으로 정의된 의미론적 관계에 전적으로 의존하지 않고 학습 데이터(Training Data)에서 발견된 패턴을 반영한다.

사전 학습된 임베딩 방법(Pretrained Embedding Method)은 이전에 수집된 데이터셋에서 학습한 표현을 제공한다. Word2Vec, GloVe, FastText는 서로 다른 학습 메커니즘을 통해 언어적 관계(Linguistic Relationship)를 포착하는 대표적인 접근법이다. 이러한 임베딩은 후속 시퀀스 모델(Downstream Sequence Model)을 초기화하고 작업 특화 학습(Task-Specific Training)에 필요한 학습량을 줄일 수 있다. 그러나 정적 임베딩(Static Embedding)은 일반적으로 주변 문맥(Surrounding Context)과 관계없이 동일한 토큰에 동일한 표현을 할당한다.

문맥적 임베딩(Contextual Embedding)은 주변 시퀀스 요소에 의존하는 표현을 생성함으로써 이러한 한계를 해결한다. 여러 의미를 가진 단어는 문장 내에서 사용되는 방식에 따라 서로 다른 벡터를 할당받을 수 있다. 순환 아키텍처(Recurrent Architecture)와 어텐션 기반 모델(Attention-Based Model)은 인접하거나 멀리 떨어진 요소의 정보를 통합하여 문맥적 표현(Contextual Representation)을 구성할 수 있다. 이러한 능력은 모호성(Ambiguity)을 해결하고 복잡한 관계를 이해하는 데 특히 중요하다.

연속적인 순차 관측값(Continuous Sequential Observation)은 임베딩 이전에 반드시 이산적인 토큰화를 수행할 필요는 없다. 수치형 센서 측정값(Numerical Sensor Measurement), 음향 특징(Acoustic Feature), 시각적 기술자(Visual Descriptor)는 선형 투영(Linear Projection), 다층 퍼셉트론(Multilayer Perceptron, MLP), 특화된 신경망 인코더(Specialized Neural Encoder)를 통해 직접 변환할 수 있다. 이러한 변환은 시간적 모델링(Temporal Modeling)과 후속 예측 작업(Downstream Prediction Task)에 필요한 정보를 보존하면서 이질적인 입력 특징(Heterogeneous Input Feature)을 적절한 잠재 공간(Latent Space)으로 매핑한다.

위치 인코딩(Positional Encoding)은 시퀀스 내부 요소의 배열에 관한 정보를 제공한다. 임베딩만으로는 일반적으로 요소의 위치를 명시적으로 나타내지 않고 요소의 정체성 또는 내용만을 표현한다. 따라서 동일한 요소가 서로 다른 순서로 구성된 시퀀스의 구조를 구분하기 위해서는 추가적인 메커니즘이 필요하다. 위치 정보(Positional Information)는 모델이 순서(Order), 상대적 거리(Relative Distance), 관측값 사이의 관계를 해석할 수 있도록 한다.

순환 신경망(Recurrent Neural Network, RNN)은 연속적인 은닉 상태 전이(Hidden State Transition)를 통해 시퀀스 순서를 반영한다. 각각의 관측값은 이전 은닉 상태(Hidden State)와 연관되어 처리되므로 시간적 정보(Temporal Information)가 모델 내부에 축적될 수 있다. 그러나 이러한 암시적 위치 표현(Implicit Positional Representation)은 긴 시퀀스에서 효과가 감소할 수 있다. 어텐션 기반 아키텍처(Attention-Based Architecture)는 셀프 어텐션(Self-Attention) 자체가 본질적으로 시퀀스 순서를 인코딩하지 않기 때문에 일반적으로 명시적인 위치 메커니즘(Explicit Positional Mechanism)을 도입한다.

절대 위치 인코딩(Absolute Positional Encoding)은 시퀀스 내부의 각 위치에 특정 표현을 할당한다. 이러한 표현은 학습 가능한 벡터(Trainable Vector)로 학습되거나 사전에 정의된 수학적 함수(Mathematical Function)를 사용하여 생성될 수 있다. 사인파 위치 인코딩(Sinusoidal Positional Encoding)은 서로 다른 주파수의 사인 함수(Sine Function)와 코사인 함수(Cosine Function)를 사용하여 위치를 연속적으로 표현한다. 위치 정보와 토큰 임베딩(Token Embedding)을 결합하면 모델은 서로 다른 시퀀스 위치에 등장하는 동일한 요소를 구분할 수 있다.

상대 위치 인코딩(Relative Positional Encoding)은 시퀀스 요소의 절대 인덱스(Absolute Index)보다 요소 사이의 거리 또는 방향적 관계(Directional Relationship)를 강조한다. 이러한 접근법은 유사한 패턴이 시퀀스의 서로 다른 위치에서 발생하는 경우에 유용하다. 회전 위치 임베딩(Rotary Positional Embedding, RoPE)과 상대 어텐션 편향(Relative Attention Bias)은 위치 관계(Positional Relationship)를 어텐션 계산(Attention Calculation)에 반영하기 위한 대안적인 메커니즘을 제공하며, 복잡하고 긴 시퀀스를 처리하도록 설계된 아키텍처를 지원한다.

시계열 및 로봇 데이터(Time Series and Robot Data)의 경우 위치 정보는 단순한 정수형 시퀀스 인덱스(Integer Sequence Index) 이상의 정보를 필요로 할 수 있다. 불규칙한 샘플링 간격(Irregular Sampling Interval), 통신 지연(Communication Delay), 비동기 센서 측정값(Asynchronous Sensor Measurement)은 서로 다른 시간적 간격을 가진 관측값을 생성할 수 있다. 타임스탬프 임베딩(Timestamp Embedding), 경과 시간 특징(Elapsed-Time Feature), 연속 시간 표현(Continuous-Time Representation)은 모델이 실제 시간적 관계를 기록된 관측값의 단순한 배열 순서와 구분할 수 있도록 한다.

특징 공학(Feature Engineering)은 학습 효과(Learning Effectiveness)를 향상시키기 위해 원시 순차 관측값(Raw Sequential Observation)으로부터 유용한 정보를 포함하는 변수를 구성하는 과정이다. 딥러닝 모델(Deep Learning Model)은 유용한 표현을 자동으로 발견할 수 있지만, 도메인 지식(Domain Knowledge)이 시스템 동작에 관한 의미 있는 정보를 제공하는 경우에는 공학적으로 설계된 특징(Engineered Feature)이 여전히 중요하다. 특징 공학은 학습 복잡도(Learning Complexity)를 감소시키고 해석 가능성(Interpretability)을 향상시키며, 학습 데이터셋이 제한적인 상황에서 모델 성능을 개선할 수 있다.

지연 특징(Lag Feature)은 지정된 시간적 오프셋(Temporal Offset)에 해당하는 과거 관측값을 표현한다. 예를 들어 산업 모니터링 시스템(Industrial Monitoring System)은 미래 장비 상태를 예측하기 위해 이전의 온도, 진동 또는 전류 측정값을 활용할 수 있다. 이동 평균(Moving Average), 분산(Variance), 최솟값(Minimum Value), 최댓값(Maximum Value)을 포함하는 이동 통계량(Rolling Statistics)은 지역적인 시간적 동작을 요약한다. 이러한 특징은 최근의 변화와 운영 안정성(Operational Stability)에 관한 압축된 표현(Compact Representation)을 제공한다.

차분(Differencing)과 변화율 특징(Rate-of-Change Feature)은 순차 측정값이 관측 시점 사이에서 어떻게 변화하는지를 나타낸다. 1차 차분(First-Order Difference)은 급격한 전이(Sudden Transition)를 드러낼 수 있으며, 고차 차분(Higher-Order Difference)은 가속도(Acceleration) 또는 움직임 동역학(Motion Dynamics)의 변화를 포착할 수 있다. 로봇공학(Robotics)에서 위치 측정값으로부터 도출된 속도(Velocity)와 가속도 특징은 움직임에 관한 중요한 정보를 제공한다. 이러한 변환은 절대 측정값(Absolute Measurement)만으로는 식별하기 어려운 관계를 드러낼 수 있다.

주파수 영역 특징 공학(Frequency-Domain Feature Engineering)은 순차 신호를 주파수 성분(Frequency Component)을 나타내는 표현으로 변환한다. 푸리에 변환(Fourier Transform), 단시간 푸리에 변환(Short-Time Fourier Transform, STFT), 웨이블릿 변환(Wavelet Transform)은 주기적 동작(Periodic Behavior)과 과도 현상(Transient Event)을 식별하기 위한 서로 다른 메커니즘을 제공한다. 이러한 기법은 특징적인 주파수 패턴이 기계적 상태(Mechanical Condition)의 변화를 나타낼 수 있는 진동 분석(Vibration Analysis), 음향 모니터링(Acoustic Monitoring), 예지 보전(Predictive Maintenance)에서 특히 유용하다.

도메인 특화 특징 공학(Domain-Specific Feature Engineering)은 순차 관측값을 생성하는 물리적 또는 운영 프로세스(Operational Process)에 관한 지식을 반영한다. 로봇 원격 측정 데이터(Robot Telemetry)는 추적 오차(Tracking Error), 모터 부하(Motor Load), 배터리 방전율(Battery Discharge Rate), 명령된 움직임(Commanded Motion)과 측정된 움직임(Measured Motion) 사이의 관계를 포함할 수 있다. 제조 시스템(Manufacturing System)은 생산 주기(Production Cycle), 장비 운영 모드(Equipment Operating Mode), 공정 지속 시간(Process Duration)을 반영할 수 있다. 이러한 특징은 계산적 표현(Computational Representation)을 의미 있는 시스템 상태(System State)와 연결하는 데 도움을 준다.

특징 공학은 학습 문제의 시간적 경계(Temporal Boundary)도 준수해야 한다. 미래 예측(Forecasting) 또는 실시간 추론(Real-Time Inference)에 사용되는 특징은 예측 시점(Prediction Time)에 이용할 수 있는 정보만으로 구성해야 한다. 정규화 매개변수(Normalization Parameter), 이동 통계량, 파생 변수(Derived Variable)는 미래 관측값이 유입되지 않도록 생성해야 한다. 이러한 제약조건(Constraint)을 유지하면 정보 누출(Information Leakage)을 방지하고 순차 학습 시스템(Sequential Learning System)에 대한 현실적인 평가(Realistic Evaluation)를 지원할 수 있다.

궁극적으로 시퀀스 표현은 정보 보존(Information Preservation), 계산 효율성(Computational Efficiency), 선택된 모델 아키텍처와의 호환성(Compatibility) 사이에서 균형을 유지해야 한다. 토큰화는 계산 단위를 결정하고, 임베딩은 의미 있는 수치 표현을 확립하며, 위치 인코딩은 순서와 시간적 관계를 보존하고, 특징 공학은 관련된 구조적 특성(Structural Characteristic)을 드러낸다. 이러한 기법은 상호 결합되어 다양한 인공지능 응용 분야(Artificial Intelligence Application)에서 효과적인 순차 학습(Sequential Learning)을 수행하기 위한 기반을 확립한다.

## 01.03 Data Preprocessing

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

데이터 전처리(Data Preprocessing)는 원시 관측값(Raw Observation)을 구조화되고 일관되며 계산에 적합한 입력(Input)으로 변환하는 순차 기계학습(Sequential Machine Learning)의 기본적인 단계이다. 순차 데이터셋(Sequential Dataset)은 가변 길이 관측값(Variable-Length Observation), 불규칙한 샘플링 간격(Irregular Sampling Interval), 일관되지 않은 측정 척도(Measurement Scale), 결측값(Missing Value), 불필요한 잡음(Noise)을 포함하는 경우가 많다. 효과적인 전처리는 신뢰할 수 있는 학습에 필요한 시간적 관계(Temporal Relationship)와 문맥 정보(Contextual Information)를 보존하면서 이러한 문제를 해결한다.

독립적인 관측값(Independent Observation)에 대한 전처리와 달리 순차 데이터 전처리(Sequential Data Preprocessing)는 요소 사이의 순서(Order)와 의존성(Dependency)을 명시적으로 고려해야 한다. 개별 관측값을 수정하는 연산(Operation)은 이후 시간 단계(Time Step)의 해석에 영향을 미치거나 의미 있는 시간적 패턴(Temporal Pattern)을 왜곡할 수 있다. 패딩과 마스킹(Padding and Masking), 윈도잉과 슬라이딩(Windowing and Sliding), 정규화(Normalization), 잡음 필터링(Noise Filtering)은 다양한 응용 분야에서 순차 정보를 준비하기 위한 상호 보완적인 기법을 제공한다.

패딩(Padding)은 서로 다른 길이의 시퀀스(Sequence)를 공통된 계산 차원(Computational Dimension)으로 확장하는 데 사용되는 기법이다. 신경망 프레임워크(Neural Network Framework)는 일반적으로 호환되는 텐서 형태(Tensor Shape)를 요구하는 배치 연산(Batch Operation)을 통해 여러 시퀀스를 동시에 처리한다. 개별 시퀀스의 길이가 서로 다른 경우 사전에 정의된 패딩 값(Padding Value)을 짧은 시퀀스의 앞부분이나 뒷부분에 추가하여 균일한 다차원 텐서(Multidimensional Tensor) 내부에서 표현할 수 있도록 한다.

후방 패딩(Post-Padding)은 마지막 유효 관측값(Valid Observation) 이후에 인위적인 요소를 추가하는 반면, 전방 패딩(Pre-Padding)은 시퀀스의 시작 부분 이전에 인위적인 요소를 삽입한다. 이러한 방식의 선택은 모델 아키텍처(Model Architecture)와 시간적 위치(Temporal Position)에 대한 의도된 해석에 따라 달라진다. 후방 패딩은 자연어 처리(Natural Language Processing, NLP)와 순환 아키텍처(Recurrent Architecture)에서 일반적으로 사용되며, 전방 패딩은 최근 관측값을 입력 윈도우(Input Window)의 끝부분에 정렬해야 하는 경우에 적합할 수 있다.

패딩은 기반 시퀀스(Underlying Sequence)의 실제 정보를 나타내지 않는 인위적인 관측값(Artificial Observation)을 추가한다. 이러한 요소가 적절한 제한 없이 처리되면 은닉 상태(Hidden State), 어텐션 가중치(Attention Weight), 통계적 계산(Statistical Calculation), 손실 함수(Loss Function)에 영향을 미칠 수 있다. 따라서 패딩은 일반적으로 유효 관측값과 인위적인 위치를 구분하고 모델 학습(Model Training)에 대한 의도하지 않은 영향을 방지하는 마스킹 메커니즘(Masking Mechanism)과 결합해야 한다.

마스킹(Masking)은 특정 계산 연산(Computational Operation)에 참여해야 하는 시퀀스 위치를 명시적으로 나타내는 표현을 생성한다. 패딩 마스크(Padding Mask)는 일반적으로 유효 요소(Valid Element)를 식별하고 패딩된 위치를 관련 계산에서 제외한다. 순환 아키텍처에서 마스킹은 인위적인 관측값이 은닉 상태를 갱신하는 것을 방지할 수 있다. 어텐션 기반 아키텍처(Attention-Based Architecture)에서 패딩 마스크는 어텐션 메커니즘(Attention Mechanism)이 유효하지 않은 시퀀스 요소에 중요도를 할당하는 것을 방지한다.

인과적 마스킹(Causal Masking)은 예측 과정에서 미래 시퀀스 요소(Future Sequence Element)에 대한 접근을 제한함으로써 다른 목적을 수행한다. 모델이 특정 위치에서 출력을 생성할 때 인과적 마스킹은 시퀀스의 이후 위치에서 발생하는 관측값에 접근하지 못하도록 한다. 이러한 메커니즘은 자기회귀 언어 모델링(Autoregressive Language Modeling), 시계열 예측(Time Series Forecasting), 실시간 로봇 예측(Real-Time Robotic Prediction)과 같이 실제 배포(Deployment) 과정에서 미래 정보를 이용할 수 없는 응용 분야에서 특히 중요하다.

과도한 패딩(Excessive Padding)은 특히 시퀀스 길이(Sequence Length)의 차이가 큰 경우 메모리 소비량(Memory Consumption)과 계산 오버헤드(Computational Overhead)를 크게 증가시킬 수 있다. 길이 기반 버킷화(Length-Based Bucketing)는 유사한 길이의 시퀀스를 동일한 배치(Batch)로 그룹화하여 인위적인 요소의 수를 감소시킨다. 동적 패딩(Dynamic Padding)은 전체 데이터셋의 전역 최대 길이(Global Maximum Length)를 사용하는 대신 각 배치에서 필요한 최대 길이까지만 시퀀스를 확장함으로써 계산 효율성을 더욱 향상시킨다.

윈도잉(Windowing)은 연속적이거나 긴 시퀀스를 기계학습 모델(Machine Learning Model)이 독립적으로 또는 집합적으로 처리할 수 있는 작은 구간(Segment)으로 분할하는 과정이다. 윈도우(Window)는 특정 예측 작업(Prediction Task) 또는 표현 작업(Representation Task)에 사용할 수 있는 순차 정보의 범위를 정의한다. 이러한 접근법은 원시 시퀀스(Raw Sequence)가 직접 처리하기에 지나치게 길거나 최근의 과거 관측값(Historical Observation)을 기반으로 반복적인 예측을 수행해야 하는 응용 분야에서 특히 유용하다.

슬라이딩 윈도우 기법(Sliding Window Technique)은 고정 길이 윈도우(Fixed-Length Window)를 원본 시퀀스(Original Sequence)에 걸쳐 이동시킴으로써 연속적인 표본(Sample)을 구성한다. 윈도우 크기(Window Size)는 각 표본에 포함되는 관측값의 수를 결정하며, 스트라이드(Stride)는 연속적인 윈도우 위치 사이의 이동 거리를 지정한다. 작은 스트라이드는 더 많은 중첩 표본(Overlapping Sample)을 생성하는 반면, 큰 스트라이드는 데이터 중복성(Data Redundancy)과 계산 요구사항(Computational Requirement)을 감소시키지만 시간적 범위(Temporal Coverage)를 덜 세밀하게 포착할 수 있다.

윈도우 크기는 시퀀스 모델(Sequence Model)이 활용할 수 있는 시간적 문맥(Temporal Context)에 직접적인 영향을 미친다. 짧은 윈도우는 최근 관측값을 강조하고 계산 비용(Computational Cost)을 감소시키지만 중요한 장기 의존성(Long-Term Dependency)을 제외할 수 있다. 긴 윈도우는 더욱 광범위한 과거 정보를 제공하는 동시에 메모리 요구사항(Memory Requirement)을 증가시키고 관련성이 낮은 관측값을 포함할 가능성이 있다. 적절한 윈도우 크기는 기반 프로세스(Underlying Process)의 특징적인 시간 척도(Time Scale)를 반영해야 한다.

미래 예측 응용 분야(Forecasting Application)에서 윈도잉은 일반적으로 과거 입력 관측값(Historical Input Observation)과 미래 목표 관측값(Future Target Observation)을 분리한다. 입력 윈도우는 예측 시점(Prediction Time) 이전에 이용할 수 있는 정보를 포함하며, 예측 지평(Forecasting Horizon)은 예측해야 하는 미래 시간 구간(Future Time Interval)을 정의한다. 응용 분야에 따라 모델은 단일 미래 관측값을 추정하거나 기반 시스템의 예상 변화 과정(Evolution)을 나타내는 여러 예측값을 생성할 수 있다.

중첩 윈도우(Overlapping Window)는 이용 가능한 학습 표본(Training Sample)의 수를 증가시키지만 인접한 표본 사이에 강한 통계적 관계(Statistical Relationship)를 발생시키기도 한다. 이러한 윈도우를 학습 데이터셋(Training Dataset)과 평가 데이터셋(Evaluation Dataset)에 무작위로 분배하면 거의 동일한 관측값이 서로 다른 데이터 분할 영역(Data Partition)에 포함될 수 있다. 시간순 분할(Chronological Splitting), 독립적인 데이터 기록 세션(Independent Recording Session), 신중하게 정의된 분할 경계(Partition Boundary)는 정보 누출(Information Leakage)을 방지하고 더욱 신뢰할 수 있는 성능 추정(Performance Estimation)을 가능하게 한다.

윈도잉 전략(Windowing Strategy)은 불규칙한 샘플링(Irregular Sampling)과 이질적인 데이터 스트림(Heterogeneous Data Stream)도 고려해야 한다. 샘플링 간격(Sampling Interval)이 일정하지 않은 경우 고정된 수의 관측값은 서로 다른 물리적 시간 길이(Physical Duration)를 나타낼 수 있다. 시간 기반 윈도우(Time-Based Window), 재샘플링(Resampling), 보간(Interpolation), 타임스탬프 인식 표현(Timestamp-Aware Representation)은 이러한 차이를 해결할 수 있다. 그러나 전처리 과정에서는 중요한 시간적 공백(Temporal Gap)을 보존하고 관측값 사이에 인위적인 관계를 생성하지 않도록 해야 한다.

정규화(Normalization)는 수치 관측값(Numerical Observation)을 기계학습 알고리즘(Machine Learning Algorithm)에 더욱 적합한 척도(Scale)로 변환하는 과정이다. 순차 데이터셋은 온도(Temperature), 압력(Pressure), 가속도(Acceleration), 전류(Electrical Current), 회전 속도(Rotational Speed)와 같이 서로 다른 물리적 단위(Physical Unit)와 수치 범위(Numerical Range)로 측정된 변수를 포함하는 경우가 많다. 적절한 스케일링(Scaling)이 수행되지 않으면 수치적 크기가 큰 변수가 최적화(Optimization)에 불균형적으로 영향을 미치고 학습 안정성(Training Stability)을 저하시킬 수 있다.

표준화(Standardization)는 수치형 특징(Numerical Feature)에서 추정된 평균(Mean)을 빼고 표준편차(Standard Deviation)로 나누어 변환하는 방법이다. 이러한 절차는 일반적으로 평균이 약 0이고 분산(Variance)이 1인 학습 특징(Training Feature)을 생성한다. 표준화는 개별 특징 내부의 상대적 변동(Relative Variation)과 시간적 관계를 보존하면서 척도 차이(Scale Difference)를 감소시키기 때문에 시계열 모델링(Time Series Modeling), 센서 분석(Sensor Analysis), 로봇 학습(Robotic Learning)에서 널리 사용된다.

최소-최대 정규화(Min-Max Normalization)는 수치 관측값을 일반적으로 0과 1 사이와 같이 사전에 정의된 범위(Predefined Range)로 매핑(Mapping)하는 방법이다. 이러한 기법은 모델이 제한된 범위의 입력값(Bounded Input Value)을 요구하거나 측정 한계(Measurement Limit)가 의미 있는 물리적 해석(Physical Interpretation)을 가지는 경우에 유용하다. 그러나 비정상적으로 크거나 작은 값이 대부분의 측정값을 좁은 수치 구간(Numerical Interval)으로 압축할 수 있으므로 최소-최대 정규화는 극단적인 관측값(Extreme Observation)에 민감할 수 있다.

강건 정규화(Robust Normalization)는 순차 데이터셋에 상당한 이상치(Outlier) 또는 비가우시안 측정값 분포(Non-Gaussian Measurement Distribution)가 포함된 경우 대안적인 접근법을 제공한다. 강건 스케일링(Robust Scaling)은 평균과 표준편차에 의존하는 대신 일반적으로 중앙값(Median)과 사분위 범위(Interquartile Range, IQR)를 사용한다. 이러한 접근법은 극단적인 측정값의 영향을 감소시키지만, 이상 탐지(Anomaly Detection)가 주요 학습 목표(Learning Objective)인 경우 실제 비정상 이벤트(Abnormal Event)가 의도하지 않게 억제되지 않도록 해야 한다.

정규화 매개변수(Normalization Parameter)는 일반적으로 학습 데이터에서만 추정해야 하며, 이후 검증 데이터(Validation Data), 테스트 데이터(Test Data), 실제 운영 관측값(Production Observation)에 일관되게 적용해야 한다. 데이터셋 분할(Dataset Partitioning) 이전에 전체 시계열로부터 통계적 매개변수(Statistical Parameter)를 계산하면 미래 상태(Future Condition)에 관한 정보가 과거 표본에 유입될 수 있다. 이러한 정보 누출은 실제 성능을 잘못 나타내는 평가 결과(Evaluation Result)를 생성하고 현실적인 배포 조건(Deployment Condition)에서 시스템의 신뢰성을 저하시킬 수 있다.

잡음 필터링(Noise Filtering)은 의미 있는 순차적 패턴(Sequential Pattern)의 해석을 방해하는 불필요한 변동(Unwanted Fluctuation)을 감소시키는 것을 목표로 한다. 잡음은 센서의 부정확성(Sensor Inaccuracy), 전기적 간섭(Electrical Interference), 환경적 외란(Environmental Disturbance), 통신 오류(Communication Error), 측정 한계(Measurement Limitation)에서 발생할 수 있다. 필터링 기법(Filtering Technique)은 관련 시스템 동작(System Behavior)을 불필요한 변동과 분리함으로써 신호 품질(Signal Quality)을 향상시키지만, 잡음과 의미 있는 정보 사이의 구분은 응용 분야에 따라 달라진다.

이동 평균 필터(Moving Average Filter)는 개별 관측값을 인접한 표본에 대해 계산된 평균값으로 대체함으로써 단기 변동(Short-Term Fluctuation)을 감소시킨다. 중앙값 필터(Median Filter)는 고립된 충격성 외란(Impulsive Disturbance)을 제거하는 데 특히 효과적인 대안적인 방법을 제공한다. 이러한 기법은 계산 효율성(Computational Efficiency)이 높지만, 부적절한 필터 윈도우 크기(Filter Window Size)는 중요한 전이(Transition)를 평활화(Smoothing)하거나 피크 측정값(Peak Measurement)을 왜곡하고 짧은 지속 시간의 이벤트(Short-Duration Event)에 대한 식별 가능성을 감소시킬 수 있다.

주파수 기반 필터링 기법(Frequency-Based Filtering Technique)은 신호 성분(Signal Component)을 주파수 특성(Frequency Characteristic)에 따라 분리한다. 저역 통과 필터(Low-Pass Filter)는 고주파 변동(High-Frequency Fluctuation)을 억제하고, 고역 통과 필터(High-Pass Filter)는 느리게 변화하는 성분을 제거하며, 대역 통과 필터(Band-Pass Filter)는 선택된 주파수 범위(Frequency Range)를 보존한다. 이러한 방법은 관련 물리적 현상(Physical Phenomenon)이 식별 가능한 주파수 대역(Frequency Band)에 존재하는 경우가 많은 음향 처리(Acoustic Processing), 진동 모니터링(Vibration Monitoring), 로봇 센싱(Robotic Sensing)에서 널리 활용된다.

실시간 잡음 필터링(Real-Time Noise Filtering)은 인과성(Causality)과 처리 지연시간(Processing Latency)에 대한 특별한 고려를 필요로 한다. 오프라인 필터링 방법(Offline Filtering Method)은 이전 및 이후 시간 단계의 관측값을 모두 사용할 수 있지만, 실시간 시스템(Real-Time System)은 일반적으로 현재 이용 가능한 정보와 과거 정보만을 사용하여 동작해야 한다. 인과적 필터(Causal Filter), 지수 이동 평균(Exponential Moving Average, EMA), 재귀적 상태 추정 방법(Recursive State Estimation Method)은 실용적인 접근법을 제공하지만, 이러한 방법의 응답 지연(Response Delay)은 운영 요구사항(Operational Requirement)을 기준으로 평가해야 한다.

전처리 연산(Preprocessing Operation)은 개별적으로 분리된 변환이 아니라 통합되고 재현 가능한 파이프라인(Integrated and Reproducible Pipeline)으로 설계해야 한다. 패딩과 마스킹은 모델 아키텍처와 일관성을 유지해야 하며, 윈도잉은 시간적 경계(Temporal Boundary)를 준수하고, 정규화는 미래 정보 누출(Future Information Leakage)을 방지하며, 잡음 필터링은 관련 신호 특성(Signal Characteristic)을 보존해야 한다. 전처리 매개변수(Preprocessing Parameter)를 기록하고 학습(Training)과 추론(Inference) 과정에서 일관된 변환을 적용하는 것은 운영 신뢰성(Operational Reliability)을 확보하는 데 필수적이다.

궁극적으로 순차 데이터 전처리는 데이터 일관성(Data Consistency), 정보 보존(Information Preservation), 계산 효율성 사이의 균형을 유지함으로써 효과적인 시간적 학습(Temporal Learning)을 위한 기반을 확립한다. 패딩, 마스킹, 윈도잉, 정규화, 필터링의 적절한 조합은 시퀀스 특성(Sequence Characteristic)과 응용 분야의 요구사항(Application Requirement)에 따라 달라진다. 신중하게 설계된 전처리 파이프라인(Preprocessing Pipeline)은 언어 처리(Language Processing), 미래 예측(Forecasting), 산업 모니터링(Industrial Monitoring), 물리적 인공지능 시스템(Physical AI System) 전반에서 모델 안정성(Model Stability), 일반화 성능(Generalization Performance), 배포 성능(Deployment Performance)을 향상시킨다.

## 01.04 Statistical Properties

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

통계적 특성(Statistical Property)은 순차 데이터(Sequential Data)의 구조(Structure), 동작(Behavior), 예측 가능성(Predictability)을 이해하기 위한 기본적인 기반을 제공한다. 독립적인 관측값(Independent Observation)과 달리 순차 관측값(Sequential Observation)은 시간 또는 순서가 있는 위치에 따라 변화하는 관계를 나타내는 경우가 많다. 이러한 관계를 분석하면 연구자와 엔지니어는 기반 패턴(Underlying Pattern)을 식별하고, 적절한 모델링 가정(Modeling Assumption)을 수립하며, 의미 있는 변동과 무작위 변동(Random Fluctuation)을 구분할 수 있다.

정상성(Stationarity), 자기상관(Autocorrelation), 계절성(Seasonality), 추세 분석(Trend Analysis)은 순차 데이터, 특히 시계열(Time Series)의 통계적 특성을 분석하는 네 가지 핵심 개념이다. 이러한 특성은 통계적 안정성(Statistical Stability), 관측값 사이의 의존성(Dependency), 반복 패턴(Recurring Pattern), 지속적인 방향성 변화(Persistent Directional Change)를 포함하는 시간적 동작(Temporal Behavior)의 서로 다른 측면을 설명한다. 이러한 특성 사이의 상호작용을 이해하면 효과적인 데이터 전처리(Data Preprocessing), 특징 공학(Feature Engineering), 모델 선택(Model Selection), 성능 평가(Performance Evaluation)를 수행할 수 있다.

정상성(Stationarity)은 확률 과정(Stochastic Process)의 통계적 특성이 시간에 따라 안정적으로 유지되는 정도를 나타낸다. 정상 과정(Stationary Process)은 관측 기간(Observation Period)에 따라 체계적으로 변화하지 않는 통계적 특성을 나타낸다. 이러한 특성은 많은 통계적 모델링 기법(Statistical Modeling Technique)이 과거 관측값(Historical Observation)에서 추정된 관계가 동일한 과정에서 생성되는 이후 관측값에도 적용될 수 있다고 가정하기 때문에 중요하다.

엄격 정상성(Strict Stationarity)은 관측값의 결합 확률 분포(Joint Probability Distribution)가 임의의 시간 이동(Time Shift)에도 변하지 않을 것을 요구한다. 이러한 정의는 모든 유한한 관측값 집합(Finite Collection of Observations)과 그 통계적 관계(Statistical Relationship)에 적용된다. 엄격 정상성은 엄밀한 이론적 기반(Theoretical Foundation)을 제공하지만, 기반 과정(Underlying Process)의 전체 확률 분포(Probability Distribution)를 일반적으로 알 수 없으므로 유한한 데이터셋(Finite Dataset)에서 이러한 특성을 검증하는 것은 어렵다.

공분산 정상성(Covariance Stationarity)이라고도 하는 약한 정상성(Weak Stationarity)은 상대적으로 덜 엄격한 조건을 적용한다. 약한 정상 과정(Weakly Stationary Process)은 일정하고 유한한 평균(Mean), 일정하고 유한한 분산(Variance), 그리고 관측값의 절대적 위치(Absolute Position)가 아닌 시간적 간격(Temporal Separation)에만 의존하는 자기공분산(Autocovariance)을 가진다. 이러한 조건은 많은 전통적인 시계열 분석 방법(Time Series Analysis Method)과 예측 알고리즘(Forecasting Algorithm)을 위한 실용적인 기반을 제공한다.

비정상 시퀀스(Nonstationary Sequence)는 시간에 따라 변화하는 통계적 특성을 나타낸다. 평균, 분산, 의존성 구조(Dependency Structure), 확률 분포는 환경 변화(Environmental Change), 운영 상태 전이(Operational Transition), 경제적 변화(Economic Development), 물리적 열화(Physical Degradation)로 인해 변화할 수 있다. 예를 들어 산업 장비(Industrial Machinery)의 진동 측정값(Vibration Measurement)은 기계 부품(Mechanical Component)이 열화되거나 장비 운영 조건(Equipment Operating Condition)이 변화함에 따라 비정상적인 특성을 나타낼 수 있다.

정상성을 조사하기 위해 여러 통계적 검정(Statistical Test)을 활용할 수 있다. 확장 디키-풀러 검정(Augmented Dickey-Fuller Test, ADF Test)은 시계열에 단위근(Unit Root)이 존재한다는 귀무가설(Null Hypothesis)을 검정한다. 반면, 콰이아트코프스키-필립스-슈미트-신 검정(Kwiatkowski-Phillips-Schmidt-Shin Test, KPSS Test)은 수준 정상성(Level Stationarity) 또는 추세 정상성(Trend Stationarity)을 귀무가설로 설정하여 검정한다. 이러한 검정을 탐색적 분석(Exploratory Analysis)과 결합하면 상호 보완적인 근거를 확보할 수 있지만, 검정 결과는 표본 크기(Sample Size), 모델 가정(Model Assumption), 매개변수 선택(Parameter Selection)에 따라 달라진다.

차분(Differencing), 추세 제거(Detrending), 로그 변환(Logarithmic Transformation), 계절 조정(Seasonal Adjustment)과 같은 변환 기법(Transformation Technique)은 특정 형태의 비정상성(Nonstationarity)을 감소시키는 데 도움을 줄 수 있다. 1차 차분(First-Order Differencing)은 연속적인 관측값 사이의 변화량을 계산하며 확률적 추세(Stochastic Trend)를 제거할 수 있다. 로그 변환은 적절한 양수 값 시퀀스(Positive-Valued Sequence)의 분산을 안정화할 수 있다. 그러나 어떠한 개별 변환도 모든 조건에서 정상성을 보장하지는 않는다.

정상성은 자기회귀 모델(Autoregressive Model, AR), 이동평균 모델(Moving Average Model, MA), 자기회귀 누적 이동평균 모델(Autoregressive Integrated Moving Average Model, ARIMA)과 같은 전통적인 예측 모델(Classical Forecasting Model)에서 특히 중요하다. 딥러닝 아키텍처(Deep Learning Architecture)는 반드시 정상성을 가진 입력값(Stationary Input)을 요구하지는 않지만, 통계적 분포(Statistical Distribution)의 상당한 변화는 여전히 일반화 성능(Generalization Performance)을 저하시킬 수 있다. 따라서 비선형 시퀀스 모델(Nonlinear Sequence Model)을 사용하는 경우에도 정상성 분석(Stationarity Analysis)은 중요한 가치를 가진다.

자기상관(Autocorrelation)은 동일한 시퀀스 내부에서 서로 다른 시간적 오프셋(Temporal Offset)을 가진 관측값 사이의 통계적 관계를 측정한다. 이러한 오프셋은 일반적으로 지연(Lag)이라고 한다. 양의 자기상관(Positive Autocorrelation)은 특정 지연만큼 떨어진 관측값이 유사한 방향으로 변화하는 경향을 나타내며, 음의 자기상관(Negative Autocorrelation)은 반대 방향으로 변화하는 관계를 나타낸다. 0에 가까운 값은 해당 지연에서 선형 의존성(Linear Dependency)이 제한적임을 의미한다.

자기상관 함수(Autocorrelation Function, ACF)는 서로 다른 지연 값(Lag Value)에 따라 상관관계(Correlation)가 어떻게 변화하는지를 나타낸다. 짧은 지연에서 강한 자기상관이 나타나는 경우 최근 관측값이 유용한 예측 정보(Predictive Information)를 포함하고 있음을 의미할 수 있다. 긴 지연에 걸쳐 지속되는 자기상관은 느린 시스템 동역학(System Dynamics), 반복 패턴, 비정상성을 반영할 수 있다. 따라서 자기상관 함수는 시간적 의존성 구조(Temporal Dependency Structure)를 조사하기 위한 중요한 도구를 제공한다.

편자기상관 함수(Partial Autocorrelation Function, PACF)는 중간 지연(Intermediate Lag)의 영향을 고려한 이후 특정 지연에서 관측값 사이의 선형 관계(Linear Relationship)를 측정한다. 이러한 구분은 순차 관측값 사이의 간접적인 관계(Indirect Relationship)에 의해 가려질 수 있는 의존성을 식별하는 데 도움을 준다. 자기상관 함수와 편자기상관 함수는 전통적인 자기회귀 모델과 이동평균 모델에서 적절한 지연 구조(Lag Structure)를 조사하기 위해 함께 사용되는 경우가 많다.

시퀀스가 추세(Trend) 또는 계절적 패턴(Seasonal Pattern)을 포함하는 경우 자기상관 분석(Autocorrelation Analysis)은 신중하게 해석해야 한다. 지속적인 상승 추세(Upward Trend)는 기반 변동(Underlying Fluctuation)이 제한적인 시간적 의존성을 나타내는 경우에도 강한 양의 자기상관을 생성할 수 있다. 이와 유사하게 반복되는 계절적 동작(Seasonal Behavior)은 특정 지연 간격(Lag Interval)에서 상관관계의 피크(Correlation Peak)를 생성할 수 있다. 이러한 성분을 제거하거나 분석 과정에서 고려하면 잔차 의존성(Residual Dependency)에 대한 해석을 개선할 수 있다.

기계학습(Machine Learning)에서 자기상관 분석은 입력 윈도우 크기(Input Window Size), 지연 특징(Lag Feature), 시간적 수용 영역(Temporal Receptive Field)을 선택하기 위한 유용한 지침을 제공한다. 의미 있는 의존성이 여러 시간 단계(Time Step)에 걸쳐 확장되는 경우 모델은 더욱 광범위한 과거 문맥(Historical Context)을 필요로 할 수 있다. 그러나 자기상관은 주로 선형 관계를 측정하므로 더욱 발전된 시퀀스 모델링 아키텍처(Sequence Modeling Architecture)가 포착할 수 있는 비선형 의존성(Nonlinear Dependency)을 식별하지 못할 수 있다.

자기상관은 센서 모니터링(Sensor Monitoring)과 로봇 시스템(Robotic System)에서 특히 중요하다. 물리적 시스템(Physical System)은 일반적으로 자신의 상태를 순간적으로 변화시킬 수 없기 때문에 위치(Position), 속도(Velocity), 온도(Temperature), 모터 전류(Motor Current)의 측정값은 시간적 의존성을 나타내는 경우가 많다. 이러한 의존성을 이해하면 정상적인 동적 동작(Normal Dynamic Behavior)을 예상하지 못한 외란(Disturbance), 장비 고장(Equipment Fault), 의도된 제어 응답(Control Response)으로부터의 편차(Deviation)와 구분할 수 있다.

계절성(Seasonality)은 시퀀스 내부에서 식별 가능하고 상대적으로 일정한 간격으로 발생하는 반복 패턴을 의미한다. 이러한 패턴은 자연적 주기(Natural Cycle), 인간 활동(Human Activity), 생산 일정(Production Schedule), 반복적인 운영 프로세스(Operational Process)와 관련될 수 있다. 일별 전력 소비량(Daily Electricity Consumption), 주간 교통 수요(Weekly Transportation Demand), 연간 온도 변화(Annual Temperature Variation), 반복적인 제조 주기(Manufacturing Cycle)는 계절적 동작의 대표적인 사례이다.

계절적 패턴은 시퀀스의 전체적인 크기와의 관계에 따라 가법적 계절성(Additive Seasonality) 또는 승법적 계절성(Multiplicative Seasonality)으로 구분할 수 있다. 가법적 계절성은 반복적인 변동의 진폭(Amplitude)이 대체로 일정하게 유지되는 경우에 발생한다. 승법적 계절성은 계절적 변동(Seasonal Fluctuation)이 기반 수준(Underlying Level)에 비례하여 증가하거나 감소하는 경우에 발생한다. 이러한 차이를 식별하면 적절한 데이터 변환(Data Transformation)과 분해 전략(Decomposition Strategy)을 수립할 수 있다.

순차 데이터셋은 서로 다른 시간 척도(Temporal Scale)에서 동시에 작동하는 다중 계절적 패턴(Multiple Seasonal Pattern)을 포함할 수 있다. 예를 들어 전력 소비량(Electricity Consumption)은 일간 주기(Daily Cycle), 주간 주기(Weekly Cycle), 연간 주기(Annual Cycle)를 나타낼 수 있다. 산업 장비는 개별 생산 주기(Production Cycle), 작업 교대(Work Shift), 유지보수 일정(Maintenance Schedule)과 관련된 반복 패턴을 나타낼 수 있다. 다중 계절 성분(Multiple Seasonal Component)을 모델링하려면 서로 다른 시간 해상도(Temporal Resolution)에 걸친 관계를 보존할 수 있는 표현 방법(Representation Method)이 필요하다.

계절성은 자기상관 분석, 스펙트럼 분석(Spectral Analysis), 시계열 분해(Time Series Decomposition)를 통해 조사할 수 있다. 반복되는 지연 간격에서 나타나는 자기상관 피크(Autocorrelation Peak)는 주기적 구조(Periodic Structure)를 나타낼 수 있으며, 주파수 영역 방법(Frequency-Domain Method)은 지배적인 진동 성분(Dominant Oscillatory Component)을 식별할 수 있다. 분해 방법(Decomposition Method)은 관측된 시퀀스를 추세 성분(Trend Component), 계절 성분(Seasonal Component), 잔차 성분(Residual Component)으로 분리하여 시간적 동작에 대한 더욱 해석 가능한 설명을 제공한다.

계절적 특징(Seasonal Feature)은 달력 변수(Calendar Variable), 순환 인코딩(Cyclical Encoding), 계절적 지연 특징(Seasonal Lag Feature), 과거 평균값(Historical Average)을 통해 기계학습 모델에 반영할 수 있다. 사인 변환(Sine Transformation)과 코사인 변환(Cosine Transformation)은 주기 경계(Cycle Boundary)에서 연속성(Continuity)을 보존하기 때문에 주기적 변수(Periodic Variable)를 표현하는 데 특히 유용하다. 예를 들어 순환 표현(Cyclical Representation)에서는 하루의 마지막 시간이 다음 날의 첫 번째 시간과 가까운 위치에 유지된다.

계절적 패턴이 영구적으로 안정된 상태를 유지한다고 가정해서는 안 된다. 생산 일정, 환경 조건(Environmental Condition), 고객 행동(Customer Behavior), 장비 구성(Equipment Configuration)의 변화는 반복 패턴의 진폭, 위상(Phase), 지속 시간(Duration)을 변화시킬 수 있다. 적응형 예측 방법(Adaptive Forecasting Method)과 지속적 모니터링(Continuous Monitoring)은 이러한 변화를 식별하고 오래된 계절성 가정(Seasonal Assumption)으로 인해 발생하는 예측 오차(Prediction Error)를 감소시키는 데 도움을 줄 수 있다.

추세 분석(Trend Analysis)은 장기간에 걸쳐 순차 관측값에서 발생하는 지속적인 방향성 변화를 조사한다. 추세는 단기 변동(Short-Term Fluctuation)만으로는 충분히 설명할 수 없는 증가, 감소 또는 더욱 복잡한 장기 동작(Long-Term Behavior)을 나타낼 수 있다. 추세는 인구 증가(Population Growth), 기술 발전(Technological Development), 환경 변화, 장비 열화(Equipment Degradation), 지속적으로 변화하는 운영 조건(Operational Condition)으로 인해 발생하는 경우가 많다.

선형 추세(Linear Trend)는 대체로 일정한 변화율(Rate of Change)로 발생하는 변화를 설명하는 반면, 비선형 추세(Nonlinear Trend)는 변화율 자체가 시간에 따라 달라지는 변화를 나타낸다. 다항 회귀(Polynomial Regression), 지수 모델(Exponential Model), 평활화 기법(Smoothing Technique), 구간별 회귀(Piecewise Regression)는 추세 구조(Trend Structure)를 추정하기 위한 서로 다른 접근법을 제공한다. 적절한 방법은 관측된 과정의 특성과 의도된 예측 또는 분석 목표(Analytical Objective)에 따라 달라진다.

결정론적 추세(Deterministic Trend)와 확률적 추세(Stochastic Trend) 사이의 차이도 구분해야 한다. 결정론적 추세는 체계적인 시간 함수(Function of Time)를 따르는 반면, 확률적 추세는 누적된 무작위 변화(Accumulated Random Change)로부터 발생하며 외란에 대한 영향이 지속적으로 나타날 수 있다. 회귀(Regression)를 통해 결정론적 추세를 제거하는 방법은 차분을 통해 확률적 추세를 처리하는 방법과 다르므로 이러한 구분은 통계적 모델링(Statistical Modeling)에서 중요하다.

이동평균(Moving Average)과 지수 평활법(Exponential Smoothing)은 단기 변동의 영향을 감소시켜 기반 추세(Underlying Trend)를 추정하는 데 일반적으로 사용된다. 국소 가중 회귀(Locally Weighted Regression)와 상태 공간 모델(State-Space Model)을 포함하는 더욱 유연한 방법은 점진적으로 변화하는 추세 구조를 포착할 수 있다. 그러나 과도한 평활화(Excessive Smoothing)는 의미 있는 전이(Transition)를 가릴 수 있으며, 불충분한 평활화(Insufficient Smoothing)는 무작위 변동을 지속적인 추세로 잘못 해석하게 만들 수 있다.

추세 분석은 예지 보전(Predictive Maintenance)과 산업 모니터링(Industrial Monitoring)에서 특히 중요하다. 모터 온도(Motor Temperature), 진동 강도(Vibration Intensity), 에너지 소비량(Energy Consumption), 기계적 추적 오차(Mechanical Tracking Error)의 점진적인 증가는 장비 상태의 악화(Deteriorating Equipment Condition)를 나타낼 수 있다. 그러나 작업 부하(Workload), 환경 조건, 센서 보정(Sensor Calibration)의 변화도 유사한 통계적 동작을 생성할 수 있으므로 관측된 추세가 반드시 인과관계(Causal Relationship)를 확립하는 것은 아니다.

구조적 단절(Structural Break)과 변화점(Change Point)은 상대적으로 짧은 기간 내에 시퀀스의 통계적 동작(Statistical Behavior)이 크게 변화하는 상황을 나타낸다. 이러한 변화는 장비 교체(Equipment Replacement), 운영 재구성(Operational Reconfiguration), 환경적 외란(Environmental Disturbance), 시스템 동역학의 변화로 인해 발생할 수 있다. 이전 조건에서 학습된 모델이 더 이상 신뢰할 수 있는 예측을 제공하지 못할 수 있으므로 이러한 전이를 탐지하는 것은 중요하다.

정상성, 자기상관, 계절성, 추세는 완전히 독립적인 특성으로 취급하기보다 통합적으로 분석해야 한다. 추세와 계절 성분은 비정상성을 발생시키고 자기상관 측정값(Autocorrelation Measurement)에 영향을 미칠 수 있다. 시퀀스를 의미 있는 성분(Meaningful Component)으로 분해하고 잔차 동작(Residual Behavior)을 조사하면 원시 관측값(Raw Observation)에서 직접 식별하기 어려운 의존성 구조를 드러낼 수 있다.

통계 분석(Statistical Analysis)은 학습 데이터셋(Training Dataset)과 평가 데이터셋(Evaluation Dataset)의 시간적 경계(Temporal Boundary)도 준수해야 한다. 추세 추정(Trend Estimation), 계절 분해(Seasonal Decomposition), 통계적 변환(Statistical Transformation)은 미래 정보(Future Information)가 과거 학습 표본(Historical Training Sample)이나 실시간 예측(Real-Time Prediction)에 유입되지 않도록 수행해야 한다. 시간순 평가(Chronological Evaluation)와 인과적으로 일관된 전처리(Causally Consistent Preprocessing)는 현실적인 성능 추정(Realistic Performance Estimation)을 확보하고 정보 누출(Information Leakage)을 방지하는 데 필수적이다.

궁극적으로 순차 데이터의 통계적 특성을 이해하는 것은 신뢰할 수 있는 시간적 모델링(Temporal Modeling)을 위한 기반을 확립한다. 정상성은 통계적 안정성을 설명하고, 자기상관은 지연 의존성(Lagged Dependency)의 특성을 나타내며, 계절성은 반복 구조(Recurring Structure)를 식별하고, 추세 분석은 지속적인 변화(Persistent Change)를 드러낸다. 이러한 개념은 상호 결합되어 산업 시스템(Industrial System), 로봇공학(Robotics), 물리적 인공지능 응용 분야(Physical AI Application) 전반에서 충분한 근거에 기반한 아키텍처 설계 결정(Architectural Decision), 강건한 미래 예측(Robust Forecasting), 이상 탐지(Anomaly Detection), 지능형 의사결정(Intelligent Decision-Making)을 지원한다.
