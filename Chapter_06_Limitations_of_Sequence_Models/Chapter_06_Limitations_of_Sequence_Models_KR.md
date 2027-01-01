**Volume 21. Sequence Model**

# 06. Limitations of Sequence Models

## 06.00 Overview of Limitations

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

시퀀스 모델(Sequence Model)은 순서가 있는 데이터(Ordered Data)를 처리하고 연속적인 관측값(Observation) 사이의 의존성(Dependency)을 포착하도록 설계된 인공지능 아키텍처(Artificial Intelligence Architecture)의 핵심 유형이다. 순환 신경망(Recurrent Neural Network, RNN), 장단기 메모리(Long Short-Term Memory, LSTM), 게이트 순환 유닛(Gated Recurrent Unit, GRU), 시퀀스-투-시퀀스(Sequence-to-Sequence, Seq2Seq) 아키텍처는 시간적 학습(Temporal Learning)의 중요한 기반을 확립하였다. 그러나 이러한 전통적인 순환 구조(Recurrent Structure)는 여러 가지 내재적 한계(Inherent Limitation)를 가지고 있다.

전통적인 시퀀스 모델(Conventional Sequence Model)의 한계는 시퀀스 길이(Sequence Length), 데이터 복잡성(Data Complexity), 연산 요구사항(Computational Requirement), 응용 규모(Application Scale)가 증가함에 따라 더욱 중요해진다. 순환 아키텍처(Recurrent Architecture)는 시간적 관계(Temporal Relationship)를 효과적으로 표현할 수 있지만, 정보 저장(Information Storage), 기울기 전파(Gradient Propagation), 순차적 연산(Sequential Computation) 메커니즘으로 인해 실질적인 제약이 발생한다. 이러한 제약을 이해하는 것은 적절한 아키텍처를 선택하고 고급 시퀀스 모델링 시스템(Advanced Sequence Modeling System)을 개발하는 데 필수적이다.

순환 시퀀스 모델(Recurrent Sequence Model)의 가장 근본적인 한계 중 하나는 장시간에 걸쳐 정보를 보존하는 능력이 제한적이라는 점이다. 전통적인 RNN은 이전에 처리된 관측값을 요약하는 은닉 상태(Hidden State)를 유지한다. 각 시간 단계(Time Step)에서 은닉 상태는 현재 입력(Current Input)과 이전 은닉 상태(Previous Hidden State)를 이용하여 갱신된다. 결과적으로 과거 정보(Historical Information)는 반복적인 변환(Transformation)을 거쳐야 하며, 이 과정에서 중요한 신호가 점진적으로 약화될 수 있다.

이러한 현상은 일반적으로 단기 기억 문제(Short-Term Memory Issue)와 관련된다. 순환 신경망은 이론적으로 장기 의존성(Long-Term Dependency)을 표현할 수 있지만, 실제 기억 용량(Memory Capacity)은 최적화의 어려움(Optimization Difficulty)과 은닉 표현(Hidden Representation)의 유한한 차원(Finite Dimensionality)에 의해 제한된다. 초기 시간 단계에서 입력된 정보는 시퀀스 전반에 걸쳐 추가적인 관측값이 처리됨에 따라 복원하기가 점점 어려워질 수 있다.

기울기 소실 문제(Vanishing Gradient Problem)는 불충분한 장기 기억(Long-Term Memory)을 유발하는 주요 수학적 원인이다. 시간 역전파(Backpropagation Through Time, BPTT) 과정에서 기울기(Gradient)는 여러 순환 변환(Recurrent Transformation)을 거쳐 역방향으로 전파된다. 이러한 변환이 반복적으로 기울기의 크기를 감소시키면 초기 관측값과 관련된 학습 신호(Learning Signal)가 극도로 작아진다. 결과적으로 모델 매개변수(Model Parameter)는 시간적으로 멀리 떨어진 사건 사이의 관계를 학습하는 데 충분한 정보를 전달받지 못한다.

기울기 폭발 문제(Exploding Gradient Problem)는 기울기 불안정성(Gradient Instability)의 반대 형태이다. 반복적인 순환 변환이 기울기의 크기를 증폭시키면 매개변수 갱신(Parameter Update)이 지나치게 커져 불안정한 최적화(Unstable Optimization) 또는 수치적 오버플로(Numerical Overflow)가 발생할 수 있다. 기울기 클리핑(Gradient Clipping)은 기울기 폭발의 영향을 줄일 수 있으며, 적절한 초기화(Initialization)와 정규화(Normalization)는 학습 안정성(Training Stability)을 향상시킬 수 있다. 그러나 이러한 기법만으로 순환 학습(Recurrent Learning)의 어려움을 완전히 제거할 수는 없다.

LSTM과 GRU 아키텍처는 특수한 게이팅 메커니즘(Gating Mechanism)을 통해 전통적인 RNN의 기억 한계를 완화하기 위해 도입되었다. 이러한 메커니즘은 순환 상태(Recurrent State) 내부에서 정보 유지(Information Retention), 수정(Modification), 제거(Removal)를 조절한다. 게이트 기반 아키텍처(Gated Architecture)는 장기 의존성 모델링(Long-Term Dependency Modeling)을 크게 개선하지만 무제한의 기억 용량을 제공하지는 않는다. 그 효과는 여전히 학습된 게이트 동작(Gate Behavior), 표현 용량(Representation Capacity), 시퀀스 길이, 학습 조건(Training Condition)에 의존한다.

또 다른 중요한 한계는 과거 정보를 고정 차원 표현(Fixed-Dimensional Representation)으로 압축하는 과정에서 발생한다. 처리된 관측값의 수와 관계없이 전통적인 순환 모델은 일반적으로 사전에 결정된 크기의 은닉 상태를 유지한다. 시퀀스가 길어지고 복잡해질수록 여러 과거 정보가 제한된 표현 용량을 공유해야 한다. 이러한 정보 압축(Information Compression)은 정확한 예측(Prediction)에 필요한 문맥 정보(Contextual Information)의 손실을 초래할 수 있다.

정보 병목(Information Bottleneck)은 전통적인 인코더-디코더 아키텍처(Encoder-Decoder Architecture)에서 특히 명확하게 나타난다. 초기 Seq2Seq 모델에서는 인코더(Encoder)가 전체 입력 시퀀스(Input Sequence)를 고정 차원의 문맥 벡터(Context Vector)로 압축하며, 이 벡터는 디코더(Decoder)를 초기화하거나 조건화하는 데 사용된다. 입력에 수많은 의미적 관계(Semantic Relationship) 또는 복잡한 구조적 의존성(Structural Dependency)이 포함되어 있으면 이러한 표현은 모든 관련 정보를 보존하지 못하여 출력 품질(Output Quality)을 저하시킬 수 있다.

연산 비효율성(Computational Inefficiency)은 전통적인 시퀀스 모델의 또 다른 주요 한계이다. 순환 아키텍처는 반복적인 상태 전이(State Transition)를 통해 관측값을 처리하며, 모든 시간 단계에서 연산 작업(Computational Operation)을 수행해야 한다. 순환 매개변수(Recurrent Parameter)는 시퀀스 전체에서 공유되지만 전체 연산 작업량(Computational Workload)은 일반적으로 시퀀스 길이에 비례하여 증가한다. 따라서 긴 시퀀스는 상당한 처리 시간(Processing Time)을 요구하며, 여러 순환 계층(Recurrent Layer)이 사용될 경우 이러한 문제가 더욱 심화된다.

게이트 기반 순환 아키텍처(Gated Recurrent Architecture)의 연산 요구사항은 일반적으로 유사한 은닉 차원(Hidden Dimension)을 가진 기본 RNN(Vanilla RNN)보다 크다. LSTM은 입력 게이트(Input Gate), 망각 게이트(Forget Gate), 출력 게이트(Output Gate), 후보 셀 상태(Candidate Cell State)를 계산하기 위해 여러 변환을 수행한다. GRU는 상대적으로 적은 게이트 연산(Gating Operation)을 사용하지만 여전히 추가적인 연산 오버헤드(Computational Overhead)를 발생시킨다. 이러한 메커니즘은 표현 능력을 향상시키는 동시에 산술 연산(Arithmetic Operation)과 메모리 트래픽(Memory Traffic)을 증가시킨다.

병렬화 한계(Parallelization Limitation)는 순환 연산(Recurrent Computation)의 순차적 특성과 밀접하게 관련된다. 특정 시간 단계의 은닉 상태는 이전 시간 단계에서 생성된 은닉 상태에 의존한다. 따라서 전통적인 비선형 순환 전이(Nonlinear Recurrent Transition)는 모든 시퀀스 위치(Sequence Position)에서 독립적으로 계산될 수 없다. 이러한 의존성은 순차적 연산 경로(Sequential Computational Path)를 형성하여 고도의 병렬 처리 하드웨어(Parallel Processing Hardware)를 효과적으로 활용하는 데 제약을 발생시킨다.

현대의 그래픽 처리 장치(Graphics Processing Unit, GPU)와 특수 인공지능 가속기(AI Accelerator)는 수많은 독립적인 연산을 동시에 실행함으로써 높은 연산 효율성(Computational Efficiency)을 달성한다. 순환 모델은 배치 요소(Batch Element), 특징 차원(Feature Dimension), 일부 내부 변환(Internal Transformation)에 대한 병렬 처리(Parallel Processing)를 활용할 수 있다. 그러나 연속적인 순환 상태 사이의 의존성은 시간 차원(Temporal Dimension)에 대한 병렬 실행(Parallel Execution)을 제한한다. 따라서 하드웨어 성능을 증가시키는 것만으로는 순차적 병목(Sequential Bottleneck)을 완전히 제거할 수 없다.

순환 모델의 학습 과정은 역전파(Backpropagation)를 위해 중간 활성값(Intermediate Activation)을 일반적으로 저장하거나 재구성해야 하므로 상당한 메모리 요구사항(Memory Requirement)을 발생시킨다. 시퀀스 길이, 배치 크기(Batch Size), 은닉 차원, 네트워크 깊이(Network Depth)가 증가함에 따라 활성값 메모리 사용량(Activation Memory Consumption)은 중요한 제약 요인이 될 수 있다. 이러한 한계로 인해 더 작은 학습 배치(Training Batch), 더 짧은 입력 시퀀스, 활성값 체크포인팅(Activation Checkpointing) 또는 기타 메모리 관리 전략(Memory Management Strategy)이 필요할 수 있다.

절단 시간 역전파(Truncated Backpropagation Through Time, TBPTT)는 순환 모델 학습의 연산 및 메모리 요구사항을 감소시키기 위해 자주 사용된다. 전체 시퀀스에 걸쳐 기울기를 전파하는 대신 학습 과정에서 시퀀스를 더 짧은 구간(Segment)으로 분할하고 기울기 전파를 사전에 결정된 시간 간격(Temporal Interval)으로 제한한다. 이러한 접근 방식은 연산 실현 가능성(Computational Feasibility)을 향상시키지만, 절단 경계(Truncation Boundary)를 넘어서는 의존성과 관련된 직접적인 학습 신호를 제한한다.

확장성 문제(Scaling Issue)는 순환 아키텍처가 점점 더 큰 데이터셋(Dataset), 고차원 관측값(High-Dimensional Observation), 복잡한 모델링 목표(Modeling Objective)에 적용될 때 발생한다. 은닉 상태의 차원을 증가시키거나 순환 계층을 추가하면 표현 용량을 향상시킬 수 있지만, 이러한 변경은 연산 비용(Computational Cost)과 최적화 복잡성(Optimization Complexity)도 증가시킨다. 또한 모델 용량(Model Capacity)의 증가가 순차적 상태 전파(Sequential State Propagation)의 근본적인 한계를 반드시 해결하는 것은 아니다.

분산 학습(Distributed Training)은 배치, 매개변수 또는 연산을 여러 처리 장치(Processing Device)에 분산함으로써 대규모 순환 신경망의 연산 요구사항을 부분적으로 해결할 수 있다. 그럼에도 불구하고 통신 오버헤드(Communication Overhead), 동기화 요구사항(Synchronization Requirement), 시간적 의존성(Temporal Dependency)은 확장 효율성(Scaling Efficiency)을 제한할 수 있다. 따라서 분산 순환 학습(Distributed Recurrent Training)의 효과는 모델 아키텍처, 하드웨어 구성(Hardware Configuration), 시퀀스 특성(Sequence Characteristic), 통신 대역폭(Communication Bandwidth) 사이의 관계에 따라 달라진다.

데이터 비효율성(Data Inefficiency)은 시퀀스 모델링의 추가적인 과제이다. 복잡한 시간적 의존성을 학습하려면 상당한 양의 대표성 있는 학습 시퀀스(Representative Training Sequence)가 필요할 수 있으며, 특히 관련 사건이 드물게 발생하거나 긴 시간 간격으로 분리되어 있을 때 더욱 그러하다. 학습 관측값에 잡음(Noise), 불완전한 정보(Incomplete Information), 불규칙한 샘플링 간격(Sampling Interval), 중요한 시간적 패턴(Temporal Pattern)에 대한 불충분한 사례가 포함되면 순환 모델은 의미 있는 관계를 식별하는 데 어려움을 겪을 수 있다.

중첩 시퀀스 윈도우(Overlapping Sequence Window)는 데이터 효율성(Data Efficiency)에 대한 해석을 더욱 복잡하게 만들 수 있다. 슬라이딩 윈도우(Sliding Window) 기법은 연속적인 관측값으로부터 수많은 학습 샘플(Training Sample)을 생성하지만, 인접한 윈도우에는 높은 상관관계(Correlation)를 가진 정보가 포함되는 경우가 많다. 윈도우 수의 증가가 반드시 독립적인 학습 경험(Independent Learning Experience)의 동일한 증가를 의미하는 것은 아니다. 부적절한 데이터셋 분할(Dataset Partitioning)은 시간적 데이터 누출(Temporal Data Leakage)을 발생시키고 오해를 유발하는 평가 결과(Evaluation Result)를 생성할 수도 있다.

시퀀스 모델의 한계는 배포 조건(Deployment Condition)이 학습 조건과 다를 때 특히 중요해진다. 시간적 패턴, 관측 빈도(Observation Frequency), 환경 조건(Environmental Condition), 운영 동작(Operational Behavior)의 변화는 예측 신뢰성(Predictive Reliability)을 저하시킬 수 있다. 순환 은닉 상태(Recurrent Hidden State)는 익숙하지 않은 관측값에 노출될 때 오류를 누적할 수 있으며, 상대적으로 안정적인 시퀀스를 기반으로 학습된 모델은 비정상적 환경(Nonstationary Environment)과 예상하지 못한 시간적 전이(Temporal Transition)에 적응하는 데 어려움을 겪을 수 있다.

자기회귀 시퀀스 생성(Autoregressive Sequence Generation)은 예측 오류(Prediction Error)의 누적이라는 또 다른 과제를 발생시킨다. 학습 과정에서는 교사 강요(Teacher Forcing)를 통해 올바른 이전 출력값을 디코더 입력(Decoder Input)으로 제공할 수 있다. 그러나 추론(Inference) 과정에서 디코더는 자신의 이전 예측값을 입력으로 사용하는 경우가 많다. 잘못된 예측은 후속 출력에 영향을 미쳐 예상 시퀀스로부터 점진적인 편차(Deviation)를 발생시킬 수 있다. 이러한 불일치는 일반적으로 노출 편향(Exposure Bias)과 관련된다.

산업용 시계열 예측(Industrial Time-Series Forecasting), 예지보전(Predictive Maintenance), 로봇 제어(Robotic Control)에서 이러한 한계는 중요한 운영상의 결과(Operational Consequence)를 초래할 수 있다. 과거의 열화 패턴(Degradation Pattern)을 유지하지 못하는 모델은 장비 고장(Equipment Failure)의 초기 징후를 놓칠 수 있다. 마찬가지로 관련 시간적 문맥(Temporal Context)을 유지하지 못하는 로봇 시스템(Robotic System)은 일관되지 않은 상태 추정(State Estimation) 또는 신뢰하기 어려운 예측을 생성할 수 있다. 연산 지연시간(Computational Latency)은 실시간 환경(Real-Time Environment)에서 순환 모델의 효과를 더욱 제한할 수 있다.

어텐션 메커니즘(Attention Mechanism)의 발전은 고정 차원 문맥 표현(Fixed-Dimensional Context Representation)과 긴 순차적 정보 경로(Sequential Information Path)의 한계에 의해 크게 촉진되었다. 어텐션(Attention)은 모델이 압축된 순환 상태에만 의존하는 대신 서로 다른 입력 위치(Input Position)와 관련된 표현에 선택적으로 접근할 수 있도록 한다. 이러한 메커니즘은 관련 과거 정보에 더욱 직접적으로 접근할 수 있게 하며 장거리 관계(Long-Distance Relationship)의 모델링 능력을 향상시킨다.

초기의 어텐션 기반 Seq2Seq 아키텍처(Attention-Based Seq2Seq Architecture)는 순환 인코더(Recurrent Encoder) 및 디코더와 학습된 정렬 메커니즘(Alignment Mechanism)을 결합하였다. 이러한 아키텍처는 디코더가 단일 문맥 벡터에 전적으로 의존하도록 하는 대신 인코더 출력(Encoder Output)으로부터 문맥 표현(Context Representation)을 동적으로 계산하였다. 이러한 발전은 정보 접근성(Information Accessibility)을 향상시켰으며, 이후 등장한 어텐션 중심 시퀀스 모델링 아키텍처(Attention-Centered Sequence Modeling Architecture)의 중요한 개념적 기반(Conceptual Foundation)을 확립하였다.

트랜스포머 아키텍처(Transformer Architecture)는 전통적인 순환 구조를 어텐션 기반 정보 처리(Attention-Based Information Processing)로 대체하고 이를 주요 시퀀스 모델링 메커니즘으로 활용함으로써 이러한 전환을 확장하였다. 셀프 어텐션(Self-Attention)은 어텐션 계층(Attention Layer) 내부에서 서로 다른 시퀀스 위치가 직접 상호작용할 수 있도록 하며, 위치 정보(Positional Information)는 순서 관계(Ordering Relationship)를 보존한다. 학습 과정에서 이러한 아키텍처는 전통적인 순환 신경망보다 시퀀스 위치 전반에 걸쳐 훨씬 높은 수준의 병렬화를 가능하게 한다.

그러나 어텐션 기반 아키텍처(Attention-Based Architecture) 역시 자체적인 연산 및 메모리 한계를 가지고 있다. 표준 완전 셀프 어텐션(Full Self-Attention)은 일반적으로 시퀀스 길이의 제곱에 비례하여 증가하는 연산 자원(Computational Resource)을 요구한다. 자기회귀 트랜스포머 추론(Autoregressive Transformer Inference) 역시 생성되는 토큰(Token) 사이의 순차적 의존성(Sequential Dependency)을 유지한다. 따라서 순환 구조를 어텐션으로 대체하는 것이 모든 시퀀스 모델링 제약을 제거하는 것은 아니며, 근본적인 연산 및 표현 절충 관계(Computational and Representational Trade-Off)를 변화시키는 것이다.

전통적인 순환 모델은 연속적인 데이터 스트림(Continuous Data Stream), 중간 수준의 시간적 의존성, 제한된 연산 자원을 가진 응용 분야에서 여전히 중요한 가치를 지닌다. 압축된 은닉 상태(Compact Hidden State)를 점진적으로 갱신하는 능력은 모든 과거 관측값을 저장하지 않고도 효율적인 스트리밍 추론(Streaming Inference)을 지원할 수 있다. 임베디드 시스템(Embedded System)과 엣지 인공지능(Edge AI) 환경에서는 적절하게 설계된 순환 아키텍처가 메모리 사용량(Memory Consumption)과 운영 효율성(Operational Efficiency) 측면에서 실질적인 이점을 제공할 수 있다.

고급 시퀀스 모델링 접근 방식(Advanced Sequence Modeling Approach)은 대안적인 정보 전파(Information Propagation) 및 기억 메커니즘(Memory Mechanism)을 통해 전통적인 한계를 극복하고자 한다. 잔차 순환 신경망(Residual Recurrent Network), 하이웨이 네트워크(Highway Network), 시간적 합성곱 신경망(Temporal Convolutional Network, TCN), 시퀀스 오토인코더(Sequence Autoencoder), 메모리 증강 신경망(Memory-Augmented Network)은 기울기 흐름(Gradient Flow), 시간적 표현(Temporal Representation), 연산 효율성, 과거 정보 접근성을 향상시키기 위한 다양한 전략을 도입한다. 현대적인 상태 공간 모델(State Space Model, SSM)은 추가적인 아키텍처 대안(Architectural Alternative)을 제공한다.

시퀀스 모델의 한계를 평가하려면 표준 벤치마크 데이터셋(Standard Benchmark Dataset)에 대한 예측 정확도(Predictive Accuracy)를 비교하는 것 이상의 접근이 필요하다. 시퀀스 길이 민감도(Sequence Length Sensitivity), 장기 의존성 유지(Long-Term Dependency Retention), 학습 처리량(Training Throughput), 추론 지연시간(Inference Latency), 메모리 사용량, 확장성(Scalability), 강건성(Robustness)도 함께 검토해야 한다. 서로 다른 시간적 범위(Temporal Horizon)와 연산 환경(Computational Environment)에서 수행되는 통제된 실험(Controlled Experiment)은 종합 성능 지표(Aggregate Performance Metric)가 드러내지 못하는 아키텍처의 취약점을 식별할 수 있다.

궁극적으로 전통적인 시퀀스 모델의 한계는 단기 기억(Short-Term Memory), 연산 비효율성(Computational Inefficiency), 제한된 병렬화(Restricted Parallelization), 확장성 문제(Scaling Issue), 데이터 비효율성(Data Inefficiency)이 상호 연결된 과제로 이해할 수 있다. 이러한 과제는 어텐션 메커니즘과 트랜스포머 아키텍처로의 역사적 전환(Historical Transition)을 설명하는 동시에 대안적인 시간적 학습 시스템(Temporal Learning System)에 대한 지속적인 연구를 촉진한다. 모든 운영 조건(Operating Condition)에서 모든 한계를 해결할 수 있는 단일 아키텍처는 존재하지 않는다.

이러한 한계에 대한 포괄적인 이해는 고급 시퀀스 모델링(Advanced Sequence Modeling)과 실용적인 인공지능 엔지니어링(Practical AI Engineering)의 기반을 제공한다. 아키텍처 선택(Architecture Selection)에서는 시간적 의존성 요구사항(Temporal Dependency Requirement), 정보 유지(Information Retention), 연산 예산(Computational Budget), 하드웨어 특성(Hardware Characteristic), 데이터 가용성(Data Availability), 배포 제약(Deployment Constraint)을 고려해야 한다. 궁극적인 목표는 단순히 순환 아키텍처를 새로운 모델로 대체하는 것이 아니라 예측 능력(Predictive Capability), 연산 효율성(Computational Efficiency), 확장성(Scalability), 운영 신뢰성(Operational Reliability) 사이에서 가장 적절한 균형을 확보하는 것이다.

## 06.01 Short Term Memory Issue

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

단기 기억 문제(Short-Term Memory Issue)는 전통적인 순환 시퀀스 모델(Conventional Recurrent Sequence Model)의 가장 근본적인 한계 중 하나이다. 순환 신경망(Recurrent Neural Network, RNN)은 순차적 관측값(Sequential Observation) 사이의 의존성(Dependency)을 포착하도록 설계되었지만, 긴 시간 간격(Temporal Interval)에 걸쳐 관련 정보를 유지하는 능력은 제한적인 경우가 많다. 이러한 취약점은 정확한 예측(Prediction)이 여러 시간 단계 이전에 발생한 사건에 의존할 때 특히 중요해진다.

전통적인 RNN은 새로운 관측값이 입력됨에 따라 지속적으로 갱신되는 내부 은닉 상태(Internal Hidden State)를 유지하면서 순차적 데이터(Sequential Data)를 처리한다. 각 시간 단계(Time Step)에서 모델은 학습된 변환(Learned Transformation)과 비선형 활성화 함수(Nonlinear Activation Function)를 통해 현재 입력(Current Input)과 이전 은닉 상태(Previous Hidden State)를 결합한다. 그 결과로 생성된 은닉 상태는 시퀀스 전체에 걸쳐 축적된 과거 정보(Historical Information)의 압축 표현(Compressed Representation)으로 기능한다.

이론적으로 순환 아키텍처(Recurrent Architecture)는 임의의 길이를 가진 시퀀스의 정보를 은닉 상태에 통합할 수 있다. 그러나 실제로는 반복적인 상태 변환(State Transformation)이 이전에 저장된 정보를 점진적으로 수정하거나 약화시키거나 덮어쓴다. 중요한 관측값과 이에 대응하는 예측 사이의 시간적 거리(Temporal Distance)가 증가함에 따라 원래의 정보가 효과적으로 접근 가능한 상태로 유지될 가능성은 감소할 수 있다.

단기 기억 문제는 시간 역전파(Backpropagation Through Time, BPTT)의 수학적 특성(Mathematical Property)과 밀접하게 관련된다. 학습 과정에서 순환 신경망은 개념적으로 여러 시간 단계에 걸쳐 펼쳐지며(Unfolding), 이를 통해 예측 오류(Prediction Error)가 연속적인 상태 전이(State Transition)를 거쳐 역방향으로 전파된다. 이러한 과정은 이전 관측값과 순환 변환(Recurrent Transformation)이 최종 예측 오류에 어떻게 기여하는지를 결정한다.

순환 시간 단계(Recurrent Time Step)에 걸친 기울기 전파(Gradient Propagation)는 상태 전이의 도함수(Derivative)를 나타내는 야코비안 행렬(Jacobian Matrix)의 반복적인 곱셈을 포함한다. 이러한 변환이 지속적으로 기울기의 크기(Gradient Magnitude)를 감소시키면 결과적인 학습 신호(Learning Signal)는 시퀀스를 따라 역방향으로 이동하면서 점차 약화된다. 결과적으로 모델 매개변수(Model Parameter)는 먼 과거에 위치한 관측값의 기여도에 대해 점점 더 약한 정보를 전달받게 된다.

이러한 현상은 기울기 소실 문제(Vanishing Gradient Problem)로 알려져 있으며, 불충분한 장기 의존성 학습(Long-Term Dependency Learning)의 주요 원인이 된다. 초기 관측값에 이후 예측을 위해 필수적인 정보가 포함되어 있더라도, 최적화(Optimization) 과정에서 해당 관측값과 관련된 기울기가 무시할 수 있을 정도로 작아지면 신경망은 대응하는 관계를 확립하지 못할 수 있다. 따라서 최근 관측값(Recent Observation)이 학습 과정에서 지배적인 영향을 미칠 수 있다.

활성화 함수(Activation Function)의 선택은 기울기 소실의 심각성에 영향을 미친다. 전통적인 순환 신경망은 하이퍼볼릭 탄젠트(Hyperbolic Tangent, Tanh) 또는 시그모이드(Sigmoid) 활성화 함수를 자주 사용하며, 이러한 함수의 도함수는 포화 영역(Saturated Region)에서 작아진다. 여러 시간 단계에 걸쳐 이러한 함수를 반복적으로 적용하면 기울기의 크기가 상당히 감소할 수 있으며, 특히 순환 가중치 변환(Recurrent Weight Transformation)이 신호 감쇠(Signal Attenuation)를 더욱 심화시키는 경우 이러한 문제가 두드러진다.

기울기 폭발(Exploding Gradient)은 반복적인 변환이 기울기의 크기를 지나치게 증폭시키는 반대의 수학적 조건(Mathematical Condition)을 나타낸다. 기울기 폭발이 정보 망각(Information Forgetting)에 직접적으로 대응하는 것은 아니지만, 최적화 과정을 불안정하게 만들고 신경망이 신뢰할 수 있는 시간적 표현(Temporal Representation)을 학습하는 것을 방해할 수 있다. 기울기 클리핑(Gradient Clipping)은 과도한 매개변수 갱신(Parameter Update)을 제어하는 데 도움이 되지만, 그 자체로 단기 기억 문제를 해결하지는 못한다.

기억 한계(Memory Limitation)의 또 다른 중요한 원인은 순환 은닉 상태(Recurrent Hidden State)의 고정된 차원성(Fixed Dimensionality)이다. 전통적인 RNN은 일반적으로 처리된 관측값의 수와 관계없이 사전에 결정된 크기의 은닉 표현(Hidden Representation)을 유지한다. 추가적인 정보가 신경망에 입력됨에 따라 이전에 저장된 정보는 새롭게 획득한 관측값 및 변화하는 시간적 패턴(Temporal Pattern)과 동일한 표현 용량(Representation Capacity)을 공유해야 한다.

이러한 고정 차원 표현(Fixed-Dimensional Representation)은 시퀀스에 수많은 독립적인 사건(Independent Event), 복잡한 관계(Complex Relationship), 다중 시간적 의존성(Multiple Temporal Dependency)이 포함되어 있을 때 정보 병목(Information Bottleneck)을 발생시킨다. 은닉 상태 차원(Hidden-State Dimension)을 증가시키면 추가적인 표현 용량을 확보할 수 있지만, 매개변수 수(Parameter Count), 연산 요구사항(Computational Requirement), 최적화 복잡성(Optimization Complexity)도 함께 증가한다. 더 큰 표현 용량만으로 과거 정보의 안정적인 보존을 보장할 수는 없다.

정보 저장(Information Storage)과 정보 접근성(Information Accessibility)의 구분은 순환 기억(Recurrent Memory)을 분석할 때 특히 중요하다. 은닉 상태는 이전 관측값의 통계적 흔적(Statistical Trace)을 유지할 수 있지만, 특정 예측을 위해 효과적으로 복원할 수 있는 형태로 정보를 보존하지 못할 수도 있다. 따라서 성공적인 장기 기억(Long-Term Memory)을 구현하려면 안정적인 정보 유지(Information Retention)와 관련 과거 표현(Historical Representation)을 검색할 수 있는 학습된 메커니즘(Learned Mechanism)이 모두 필요하다.

단기 기억 문제는 긴 문장이나 확장된 문서를 처리하는 자연어 처리(Natural Language Processing, NLP) 작업에서 명확하게 나타난다. 특정 단어나 구문을 이해하려면 여러 위치 이전에 도입된 문맥 정보(Contextual Information)가 필요할 수 있다. 전통적인 RNN은 국소적 문법 관계(Local Grammatical Relationship)를 성공적으로 포착할 수 있지만, 장거리 의미적 의존성(Long-Distance Semantic Dependency)을 보존하는 데 어려움을 겪어 불완전한 문맥 이해(Contextual Understanding) 또는 일관되지 않은 시퀀스 예측(Sequence Prediction)을 초래할 수 있다.

유사한 한계는 미래 관측값이 여러 시간적 규모(Temporal Scale)에 걸친 과거 패턴(Historical Pattern)에 의존하는 시계열 예측(Time-Series Forecasting)에서도 발생한다. 모델은 최근 변동(Recent Fluctuation)을 정확하게 포착하면서도 장기 추세(Long-Term Trend), 계절적 관계(Seasonal Relationship), 변수 사이의 지연된 상호작용(Delayed Interaction)을 인식하지 못할 수 있다. 아키텍처가 추가적인 과거 정보를 효과적으로 유지할 수 없다면 입력 윈도우 길이(Input Window Length)를 증가시키더라도 예측 성능(Forecasting Performance)이 반드시 향상되는 것은 아니다.

산업용 예지보전(Industrial Predictive Maintenance)은 이러한 한계를 보여주는 실질적인 사례이다. 장비 열화(Equipment Degradation)는 장기간의 운영 기간(Operational Period)에 걸쳐 점진적으로 진행될 수 있으며, 측정 가능한 고장(Failure)이 발생하기 훨씬 이전에 초기 경고 신호(Early Warning Signal)가 나타날 수 있다. 최근 센서 관측값(Sensor Observation)에 지배적으로 의존하는 순환 모델은 이러한 과거 지표(Historical Indicator)를 간과하여 점진적인 성능 저하(Progressive Deterioration)를 식별하고 충분히 이른 시점에 유지보수 예측(Maintenance Prediction)을 제공하는 능력이 저하될 수 있다.

로봇공학(Robotics)과 자율 시스템(Autonomous System)에서 단기 기억의 한계는 상태 추정(State Estimation), 환경 이해(Environmental Understanding), 순차적 의사결정(Sequential Decision-Making)에 영향을 미칠 수 있다. 부분 관측 가능성(Partial Observability) 조건에서 작동하는 로봇은 이전에 탐지한 장애물(Obstacle), 환경 구성(Environmental Configuration), 실행된 행동(Executed Action)을 기억해야 할 수 있다. 관련 정보가 점진적으로 망각되면 결과적인 내부 상태(Internal State)는 신뢰할 수 있는 자율주행(Navigation), 계획(Planning), 제어(Control)를 수행하기에 불충분해질 수 있다.

장단기 메모리(Long Short-Term Memory, LSTM) 신경망은 순환 아키텍처에서 장기 의존성을 학습하는 어려움을 해결하기 위해 특별히 도입되었다. LSTM은 입력 게이트(Input Gate), 망각 게이트(Forget Gate), 출력 게이트(Output Gate)와 함께 전용 셀 상태(Dedicated Cell State)를 도입한다. 이러한 구성요소는 신경망을 통과하는 정보 흐름(Information Flow)을 조절하고, 연속적인 시간 단계에 걸쳐 과거 표현을 보존하거나 수정하기 위한 더욱 제어된 메커니즘을 제공한다.

LSTM의 셀 상태(Cell State)는 더 긴 시간 간격에 걸쳐 기울기 전파를 촉진할 수 있는 가산적 갱신 메커니즘(Additive Update Mechanism)을 지원한다. 망각 게이트의 값이 충분히 1에 가까운 상태로 유지되면 이전에 저장된 정보는 직접적인 기억 경로(Direct Memory Path)를 따라 상대적으로 제한된 감쇠(Attenuation)만을 경험하면서 연속적인 셀 상태 전이(Cell-State Transition)를 통과할 수 있다. 이러한 메커니즘은 전통적인 RNN의 특징인 반복적인 비선형 변환(Nonlinear Transformation)에 대한 의존성을 감소시킨다.

입력 게이트는 새롭게 생성된 정보가 셀 상태에 얼마나 많이 통합되어야 하는지를 결정하며, 망각 게이트는 기존 정보(Existing Information)의 유지 정도를 조절한다. 출력 게이트는 저장된 정보(Stored Information)가 은닉 표현에 어떻게 기여하는지를 제어한다. 이러한 메커니즘은 상호 결합되어 LSTM이 모든 과거 관측값을 무차별적으로 유지하거나 덮어쓰는 대신 선택적 기억 동작(Selective Memory Behavior)을 학습할 수 있도록 한다.

게이트 순환 유닛(Gated Recurrent Unit, GRU)은 단순화된 게이팅 아키텍처(Gating Architecture)를 통해 순환 기억을 향상시키는 대안적인 접근 방식(Alternative Approach)을 제공한다. 갱신 게이트(Update Gate)는 이전에 유지된 정보와 새롭게 생성된 표현 사이의 균형을 조절하며, 리셋 게이트(Reset Gate)는 후보 상태 연산(Candidate-State Computation)에 대한 과거 정보의 기여도를 제어한다. 이러한 메커니즘은 별도의 셀 상태를 요구하지 않으면서 시간적 정보 보존(Temporal Information Preservation) 능력을 향상시킨다.

이러한 개선에도 불구하고 LSTM과 GRU 아키텍처는 단기 기억 문제를 완전히 제거하지는 못한다. 이들의 기억 동작(Memory Behavior)은 학습된 게이트 결정(Gating Decision), 유한한 표현 용량(Finite Representational Capacity), 학습 데이터(Training Data), 최적화 조건(Optimization Condition)에 의존한다. 반복적인 부분 망각(Partial Forgetting)은 충분히 긴 시퀀스에 걸쳐 여전히 정보 열화(Information Degradation)를 발생시킬 수 있으며, 특히 서로 경쟁하는 수많은 의존성을 동시에 표현해야 할 때 이러한 문제가 심화된다.

절단 시간 역전파(Truncated Backpropagation Through Time, TBPTT)는 순환 기억 학습(Recurrent Memory Learning)에 추가적인 실질적 제약을 도입한다. TBPTT는 기울기 전파를 사전에 정의된 시간 단계 수로 제한함으로써 학습 과정의 연산 및 메모리 요구사항(Memory Requirement)을 감소시킨다. 은닉 상태가 구간 경계(Segment Boundary)를 넘어 전달될 수는 있지만, 해당 경계를 넘어서는 의존성에 대한 직접적인 기울기 기반 학습(Gradient-Based Learning)은 제한된다.

다양한 최적화 전략(Optimization Strategy)은 순환 기억 성능(Recurrent Memory Performance)을 부분적으로 향상시킬 수 있다. 직교 순환 가중치 초기화(Orthogonal Recurrent Weight Initialization), 적절한 활성화 함수, 정규화 기법(Normalization Technique), 잔차 연결(Residual Connection), 신중하게 선택된 학습률(Learning Rate)은 더욱 안정적인 기울기 전파에 기여할 수 있다. 그러나 이러한 기법은 주로 학습 조건을 개선하는 것이며, 제한 없는 과거 정보 저장이나 검색(Retrieval)을 보장하지는 않는다.

단기 기억 문제를 평가하려면 관련 입력(Relevant Input)과 예측 대상(Prediction Target) 사이의 시간적 거리를 체계적으로 변화시키는 통제된 실험(Controlled Experiment)이 필요하다. 합성 기억 작업(Synthetic Memory Task), 지연 예측 실험(Delayed Prediction Experiment), 시퀀스 복사 벤치마크(Sequence-Copying Benchmark)는 의존성 길이(Dependency Length)가 증가함에 따라 모델 성능(Model Performance)이 어떻게 변화하는지를 식별하는 데 도움이 된다. 이러한 평가는 전통적인 종합 정확도 지표(Aggregate Accuracy Metric)가 드러내지 못할 수 있는 기억 한계를 밝혀낸다.

어텐션 메커니즘(Attention Mechanism)은 과거 정보에 접근하기 위한 근본적으로 다른 접근 방식을 제공한다. 모든 관련 문맥(Context)이 단일 순환 상태(Single Recurrent State) 내부에 압축된 상태로 유지되도록 요구하는 대신, 어텐션(Attention)은 모델이 이전 시퀀스 위치(Sequence Position)와 관련된 표현을 선택적으로 검색할 수 있도록 한다. 이러한 능력은 긴 순환 변환 경로(Recurrent Transformation Path)에 대한 의존성을 감소시키고 시간적으로 멀리 떨어진 문맥 정보에 대한 접근성을 향상시킨다.

트랜스포머 아키텍처(Transformer Architecture)는 셀프 어텐션(Self-Attention)을 통해 이러한 원리를 확장하여 개별 어텐션 계층(Attention Layer) 내부에서 시퀀스 위치 사이의 직접적인 상호작용(Direct Interaction)을 가능하게 한다. 트랜스포머(Transformer)는 자체적인 문맥 길이(Context Length) 및 연산 제약(Computational Constraint)을 도입하지만, 전통적인 순환 구조와 관련된 정보 전파(Information Propagation)의 어려움을 상당히 감소시킨다. 메모리 증강 신경망(Memory-Augmented Network)과 기타 고급 아키텍처(Advanced Architecture)는 과거 정보 유지를 위한 상호 보완적인 접근 방식(Complementary Approach)을 제공한다.

궁극적으로 단기 기억 문제는 기울기 전파(Gradient Propagation), 표현 용량(Representation Capacity), 정보 접근성(Information Accessibility), 학습 방법론(Training Methodology) 사이의 상호작용을 반영한다. 이러한 관계를 이해하는 것은 적절한 시퀀스 모델링 아키텍처(Sequence Modeling Architecture)를 선택하는 데 필수적이다. 효과적인 시간적 학습(Temporal Learning)은 단순히 더 긴 시퀀스를 처리하는 것이 아니라 정확한 예측 또는 의사결정(Decision-Making)에 필요한 시점마다 관련 과거 정보를 보존하고 식별하며 검색할 수 있는 능력을 요구한다.

## 06.02 Computation Inefficiency

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

연산 비효율성(Computational Inefficiency)은 전통적인 시퀀스 모델(Conventional Sequence Model)의 주요 한계로, 특히 긴 시퀀스(Long Sequence), 고차원 관측값(High-Dimensional Observation), 대규모 데이터셋(Large-Scale Dataset)을 처리할 때 두드러진다. 순환 신경망(Recurrent Neural Network, RNN), 장단기 메모리(Long Short-Term Memory, LSTM), 게이트 순환 유닛(Gated Recurrent Unit, GRU)은 반복적인 상태 변환(State Transformation)에 의존하며, 이러한 구조는 학습(Training)과 추론(Inference) 과정 모두에서 상당한 연산 요구사항(Computational Requirement)을 발생시킨다.

순환 모델(Recurrent Model)의 근본적인 연산 구조(Computational Structure)는 일련의 의존적인 상태 전이(Dependent State Transition)를 통해 순차적 관측값(Sequential Observation)을 처리하는 방식으로 구성된다. 각 시간 단계(Time Step)에서 신경망은 현재 입력(Current Input)과 이전 은닉 상태(Previous Hidden State)를 결합하여 갱신된 표현(Updated Representation)을 생성한다. 동일한 모델 매개변수(Model Parameter)가 시퀀스 전체에 걸쳐 재사용되지만, 관련 연산 작업(Computational Operation)은 연속적인 관측값에 대해 반복적으로 수행되어야 한다.

전통적인 RNN의 연산 복잡도(Computational Complexity)는 주로 시퀀스 길이(Sequence Length), 입력 차원(Input Dimensionality), 은닉 상태 차원(Hidden-State Dimensionality), 배치 크기(Batch Size), 네트워크 깊이(Network Depth)에 따라 결정된다. 입력 차원이 D, 은닉 차원이 H, 시퀀스 길이가 T인 밀집 순환 계층(Dense Recurrent Layer)의 경우, 단일 시퀀스에 대한 순전파 연산(Forward Computation)은 일반적으로 O(T(DH + H²))의 복잡도를 가진다. 따라서 은닉 차원의 증가는 연산 비용(Computational Cost)을 상당히 증가시킬 수 있다.

매개변수 공유(Parameter Sharing)는 학습 가능한 매개변수(Trainable Parameter)의 수가 시퀀스 길이에 따라 직접적으로 증가하지 않는다는 점에서 순환 아키텍처(Recurrent Architecture)의 중요한 장점이다. 그러나 매개변수 효율성(Parameter Efficiency)을 연산 효율성(Computational Efficiency)과 혼동해서는 안 된다. 상대적으로 적은 수의 매개변수를 가진 순환 신경망이라도 이러한 매개변수가 수천 개의 시간 단계에 걸쳐 반복적으로 적용되면 상당한 연산량(Computational Workload)이 필요할 수 있다.

연산 요구사항은 LSTM 및 GRU와 같은 게이트 기반 순환 아키텍처(Gated Recurrent Architecture)에서 더욱 중요해진다. 일반적으로 각 시간 단계에서 단일 후보 상태 변환(Candidate-State Transformation)을 수행하는 전통적인 RNN과 달리, 게이트 기반 아키텍처(Gated Architecture)는 정보 유지(Information Retention)와 수정(Modification)을 조절하기 위해 여러 중간 표현(Intermediate Representation)을 계산한다. 이러한 추가적인 변환은 시간적 모델링 능력(Temporal Modeling Capability)을 향상시키지만 더 많은 산술 연산(Arithmetic Operation)과 메모리 요구사항(Memory Requirement)을 발생시킨다.

LSTM 셀(LSTM Cell)은 일반적으로 입력 게이트(Input Gate), 망각 게이트(Forget Gate), 출력 게이트(Output Gate), 후보 셀 상태(Candidate Cell State)와 관련된 네 가지 주요 아핀 변환(Affine Transformation)을 수행한다. 동일한 입력 차원과 은닉 차원을 기준으로 할 때, 주요 행렬 곱셈 작업량(Matrix Multiplication Workload)은 전통적인 RNN 셀의 약 네 배에 해당한다. 또한 셀 상태(Cell State)를 갱신하고 결과적인 은닉 표현(Hidden Representation)을 계산하기 위해 추가적인 요소별 연산(Element-Wise Operation)이 필요하다.

GRU는 갱신 게이트(Update Gate), 리셋 게이트(Reset Gate), 후보 은닉 상태(Candidate Hidden State)와 관련된 세 가지 주요 아핀 변환을 사용한다. 따라서 동일한 차원을 가진 LSTM보다 일반적으로 연산 요구사항이 낮다. 그럼에도 불구하고 실제 실행 시간(Execution Time)의 차이는 구현 효율성(Implementation Efficiency), 하드웨어 특성(Hardware Characteristic), 메모리 접근 패턴(Memory Access Pattern), 최적화된 순환 커널(Optimized Recurrent Kernel)의 가용성(Availability)에 따라 달라진다.

순환 상태(Recurrent State) 사이의 순차적 의존성(Sequential Dependency)은 연산 비효율성의 추가적인 원인이 된다. 특정 시간 단계의 은닉 표현은 일반적으로 이전 은닉 상태가 사용 가능한 상태가 되기 전까지 최종적으로 결정될 수 없다. 이러한 의존성은 시퀀스 길이에 따라 증가하는 연산 임계 경로(Computational Critical Path)를 형성하며, 순환 연산(Recurrent Computation)을 동시에 실행할 수 있는 범위를 제한한다.

현대의 그래픽 처리 장치(Graphics Processing Unit, GPU)와 특수 인공지능 가속기(AI Accelerator)는 대규모 병렬 연산(Massively Parallel Computation)을 통해 높은 처리량(Throughput)을 달성하도록 설계된다. 순환 아키텍처는 배치 요소(Batch Element), 특징 차원(Feature Dimension), 게이트 연산(Gate Computation)에 대한 병렬성(Parallelism)을 활용할 수 있다. 그러나 시간적 의존성(Temporal Dependency)은 연속적인 시퀀스 위치(Sequence Position)에 대한 병렬 실행(Parallel Execution)을 제한하여 가용 연산 자원(Computational Resource)의 완전한 활용을 방해할 수 있다.

순환 모델이 작은 배치(Small Batch) 또는 상대적으로 좁은 은닉 표현(Narrow Hidden Representation)을 처리할 때 하드웨어 활용률(Hardware Utilization)은 특히 중요한 문제가 된다. 개별 행렬 연산(Matrix Operation)은 사용 가능한 처리 장치(Processing Unit)를 완전히 활용하기에 충분한 연산 작업량을 제공하지 못할 수 있다. 작은 연산을 반복적으로 실행하면 유효 산술 연산(Useful Arithmetic Computation)에 비해 커널 실행 오버헤드(Kernel Launch Overhead), 동기화 비용(Synchronization Cost), 비효율적인 메모리 전송(Memory Transfer)이 증가할 수도 있다.

순환 신경망의 학습은 시간 역전파(Backpropagation Through Time, BPTT)를 통해 추가적인 연산 요구사항을 발생시킨다. 순전파(Forward Pass) 과정에서 모델은 시퀀스 전체에 걸쳐 중간 은닉 상태(Intermediate Hidden State)와 기타 활성값(Activation Value)을 생성한다. 역전파(Backward Pass) 과정에서는 기울기(Gradient)가 이러한 상태 전이를 시간적 역순(Reverse Temporal Order)으로 통과해야 하므로 수많은 시간 단계에 걸쳐 추가적인 연산 작업과 의존성이 발생한다.

순환 모델 학습의 메모리 요구사항 역시 시퀀스 길이에 따라 증가한다. 정확한 기울기 계산(Gradient Computation)을 위해 중간 활성값(Intermediate Activation)은 일반적으로 저장되거나 재구성된다. 기본 순환 계층(Basic Recurrent Layer)의 경우 활성값 저장량(Activation Storage)은 일반적으로 시퀀스 길이, 배치 크기, 은닉 차원의 곱에 비례하여 증가한다. 게이트 기반 아키텍처는 게이트 활성값(Gate Activation), 후보 표현(Candidate Representation), 내부 기억 상태(Internal Memory State)를 위한 추가적인 저장 공간(Storage Space)을 요구한다.

높은 활성값 메모리 요구사항(Activation Memory Requirement)은 학습 과정에서 사용 가능한 최대 배치 크기(Maximum Feasible Batch Size)를 제한할 수 있다. 작은 배치는 가속기 활용률(Accelerator Utilization)을 감소시키고 데이터셋을 처리하는 데 필요한 최적화 단계(Optimization Step)의 수를 증가시킬 수 있다. 결과적으로 메모리 한계(Memory Limitation)는 학습 처리량(Training Throughput)을 감소시키고 하나의 학습 에포크(Training Epoch)를 완료하는 데 필요한 전체 실행 시간을 증가시킴으로써 간접적으로 연산 비효율성을 초래할 수 있다.

절단 시간 역전파(Truncated Backpropagation Through Time, TBPTT)는 순환 모델의 학습 비용(Training Cost)을 제어하기 위한 실용적인 방법을 제공한다. 기울기 계산을 위해 전체 시퀀스를 유지하는 대신 모델은 더 짧은 구간(Segment)을 처리하고 역방향 전파(Backward Propagation)를 사전에 결정된 시간 간격(Temporal Interval)으로 제한한다. 이러한 접근 방식은 최대 활성값 메모리 사용량(Peak Activation Memory)을 감소시키고 연속적인 시퀀스 학습(Continuous Sequence Training)을 더욱 용이하게 하지만, 구간 경계(Segment Boundary)를 넘어서는 직접적인 학습을 제한한다.

활성값 체크포인팅(Activation Checkpointing)은 선택된 중간 표현을 저장하고 역전파 과정에서 생략된 활성값을 재구성함으로써 메모리 사용량(Memory Consumption)을 감소시키는 또 다른 전략이다. 이러한 기법은 더 낮은 메모리 요구사항을 확보하기 위해 추가적인 연산을 수행하는 절충 방식(Trade-Off)이다. 체크포인팅(Checkpointing)은 더 큰 배치 또는 더 긴 시퀀스의 사용을 가능하게 하지만, 그 효과는 하드웨어 활용률의 향상이 재연산 비용(Recomputation Cost)을 상쇄하고도 남는지에 따라 달라진다.

가변 길이 시퀀스(Variable-Length Sequence)는 순환 모델을 배치 단위로 학습할 때 추가적인 연산 문제를 발생시킨다. 배치 내부의 관측값은 서로 다른 시퀀스 길이를 가지는 경우가 많으므로, 일반적으로 짧은 시퀀스에 패딩(Padding)을 적용하여 가장 긴 시퀀스의 길이와 일치시킨다. 구현 과정에서 패딩된 위치(Padded Position)를 명시적으로 건너뛰지 않는다면 신경망은 학습 목표(Learning Objective)에 의미 있는 정보를 제공하지 않는 인위적인 입력(Artificial Input)에 대해 불필요한 순환 연산을 수행할 수 있다.

시퀀스 패킹(Sequence Packing), 길이 기반 버킷팅(Length-Based Bucketing), 적절한 마스킹 전략(Masking Strategy)은 가변 길이 입력(Variable-Length Input)과 관련된 연산 낭비(Computational Waste)를 감소시킬 수 있다. 패킹(Packing)은 이를 지원하는 순환 모델 구현에서 패딩된 위치를 건너뛸 수 있도록 하며, 버킷팅(Bucketing)은 유사한 길이의 시퀀스를 동일한 배치로 그룹화한다. 마스킹(Masking)은 유효하지 않은 위치(Invalid Position)가 학습에 영향을 미치는 것을 방지하지만, 해당 위치에서 수행되는 연산을 자동으로 제거하지는 않는다.

연산 비효율성은 자기회귀 시퀀스 생성(Autoregressive Sequence Generation) 과정에서도 명확하게 나타난다. 순환 인코더-디코더 아키텍처(Recurrent Encoder-Decoder Architecture)에서 생성되는 각 출력은 이전에 생성된 토큰(Previously Generated Token)과 현재 디코더 상태(Current Decoder State)에 의존할 수 있다. 결과적으로 출력 시퀀스(Output Sequence)는 일반적으로 점진적으로 생성되어야 한다. 따라서 모델 자체가 상대적으로 적은 수의 매개변수를 포함하더라도 더 긴 출력은 추론 지연시간(Inference Latency)을 증가시킨다.

빔 탐색(Beam Search)과 같은 고급 디코딩 전략(Advanced Decoding Strategy)은 여러 후보 출력 시퀀스(Candidate Output Sequence)를 동시에 유지함으로써 추가적인 연산 오버헤드(Computational Overhead)를 발생시킨다. 각 후보는 순환 상태 갱신(Recurrent State Update), 확률 계산(Probability Computation), 순위 결정 연산(Ranking Operation)을 요구한다. 빔 탐색은 특정 응용 분야에서 출력 품질(Output Quality)을 향상시킬 수 있지만, 빔 너비(Beam Width)를 증가시키면 일반적으로 연산 작업량, 메모리 사용량, 추론 지연시간이 증가한다.

산업 응용 분야(Industrial Application)에서 연산 비효율성은 운영 성능(Operational Performance)에 직접적인 영향을 미칠 수 있다. 고주파 센서 모니터링(High-Frequency Sensor Monitoring), 로봇 제어(Robotic Control), 음성 인식(Speech Recognition), 연속적 이상 탐지(Continuous Anomaly Detection)는 엄격한 시간적 마감 조건(Temporal Deadline) 내에서 예측을 수행해야 할 수 있다. 높은 예측 정확도(Predictive Accuracy)를 제공하더라도 요구되는 속도로 관측값을 처리할 수 없는 순환 모델은 통계적 성능(Statistical Performance)에도 불구하고 실시간 배포(Real-Time Deployment)에 적합하지 않을 수 있다.

엣지 인공지능(Edge AI) 환경은 처리 용량(Processing Capacity), 전력 소비(Power Consumption), 열 관리(Thermal Management), 메모리 가용성(Memory Availability)과 관련된 추가적인 제약을 부과한다. 긴 관측 윈도우(Observation Window) 또는 여러 순환 계층(Recurrent Layer)이 필요한 경우 반복적인 순환 연산은 에너지 소비(Energy Consumption)를 증가시킬 수 있다. 그러나 전체 과거 윈도우(Historical Window)를 반복적으로 평가하는 대신 지속적인 은닉 상태(Persistent Hidden State)를 사용하여 스트리밍 관측값(Streaming Observation)을 점진적으로 처리하면 경량 순환 모델(Compact Recurrent Model)은 여전히 높은 효율성을 유지할 수 있다.

여러 구현 전략(Implementation Strategy)은 모델 아키텍처를 근본적으로 변경하지 않고도 순환 연산 효율성(Recurrent Computational Efficiency)을 향상시킬 수 있다. 융합 순환 커널(Fused Recurrent Kernel)은 여러 게이트 연산과 요소별 연산을 결합하여 커널 실행 오버헤드와 중간 메모리 전송(Intermediate Memory Transfer)을 감소시킨다. 혼합 정밀도 연산(Mixed-Precision Computation), 양자화(Quantization), 최적화된 행렬 곱셈(Optimized Matrix Multiplication), 하드웨어 특화 실행 라이브러리(Hardware-Specific Execution Library)는 처리량을 더욱 향상시키고 자원 사용량(Resource Consumption)을 감소시킬 수 있다.

아키텍처 최적화(Architectural Optimization)는 연산 요구사항을 감소시키기 위한 상호 보완적인 기회를 제공한다. 적절한 은닉 차원을 선택하고, 불필요한 순환 계층을 제한하며, 투영 계층(Projection Layer)을 사용하고, 연산 비용이 높은 순환 구성요소(Recurrent Component)를 경량 대안(Lightweight Alternative)으로 대체하면 효율성을 향상시킬 수 있다. 그러나 모델 용량(Model Capacity)을 지나치게 감소시키면 중요한 시간적 의존성을 표현하는 능력이 저하될 수 있으므로 이러한 변경은 신중하게 평가되어야 한다.

어텐션 기반 아키텍처(Attention-Based Architecture)는 시퀀스 위치 전반에 걸쳐 더욱 높은 수준의 병렬 처리를 가능하게 함으로써 순환 모델의 특정 연산 한계(Computational Limitation)를 해결한다. 학습 과정에서 셀프 어텐션(Self-Attention)은 전통적인 순차적 상태 전이를 요구하지 않고 여러 위치 사이의 상호작용(Interaction)을 계산할 수 있다. 그럼에도 불구하고 표준 완전 셀프 어텐션(Full Self-Attention)은 시퀀스 길이에 대해 이차 연산 복잡도(Quadratic Computational Complexity)를 발생시키므로 장문맥 응용 분야(Long-Context Application)에서 또 다른 효율성 문제를 초래한다.

시간적 합성곱 신경망(Temporal Convolutional Network, TCN), 구조화된 상태 공간 모델(Structured State Space Model, SSM), 기타 고급 시퀀스 아키텍처(Advanced Sequence Architecture)는 대안적인 연산 절충 관계(Computational Trade-Off)를 제공한다. 시간적 합성곱(Temporal Convolution)은 공유 필터(Shared Filter)를 통해 병렬 처리를 지원하며, 특정 상태 공간 정식화(State Space Formulation)는 효율적인 시퀀스 연산(Sequence Computation)과 점진적 추론(Incremental Inference)을 가능하게 한다. 이러한 아키텍처의 상대적인 장점은 시퀀스 길이, 표현 요구사항(Representation Requirement), 하드웨어 지원(Hardware Support), 응용 분야별 제약(Application-Specific Constraint)에 따라 달라진다.

연산 효율성을 평가하려면 이론적 연산 횟수(Theoretical Operation Count) 또는 모델 매개변수 크기(Model Parameter Size)를 검토하는 것 이상의 접근이 필요하다. 학습 처리량, 추론 지연시간, 최대 메모리 사용량(Peak Memory Consumption), 가속기 활용률, 에너지 소비, 연산 비용을 대표성 있는 작업 부하(Representative Workload)에서 측정해야 한다. 또한 의미 있는 결론을 도출하기 위해 비교 실험에서는 시퀀스 길이, 배치 크기, 수치 정밀도(Numerical Precision), 하드웨어 구성(Hardware Configuration), 예측 성능(Predictive Performance)을 통제해야 한다.

궁극적으로 전통적인 시퀀스 모델의 연산 비효율성은 반복적인 상태 변환(Repeated State Transformation), 게이팅 오버헤드(Gating Overhead), 시간적 의존성(Temporal Dependency), 메모리 요구사항(Memory Requirement), 하드웨어 활용률(Hardware Utilization) 사이의 상호작용에서 발생한다. 이러한 한계를 해결하려면 모델 아키텍처(Model Architecture), 학습 방법론(Training Methodology), 데이터 처리(Data Processing), 배포 인프라(Deployment Infrastructure) 전반에 걸친 통합적 최적화(Coordinated Optimization)가 필요하다. 궁극적인 목표는 실질적인 연산 및 운영 제약(Computational and Operational Constraint)을 충족하면서 신뢰할 수 있는 시간적 모델링(Temporal Modeling)을 달성하는 것이다.

## 06.03 Parallelization Limitations

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

병렬화 한계(Parallelization Limitation)는 전통적인 순환 시퀀스 모델(Conventional Recurrent Sequence Model)의 가장 중요한 아키텍처 제약(Architectural Constraint) 중 하나이다. 순환 신경망(Recurrent Neural Network, RNN), 장단기 메모리(Long Short-Term Memory, LSTM), 게이트 순환 유닛(Gated Recurrent Unit, GRU)은 상호 의존적인 상태 전이(Dependent State Transition)를 통해 순차적 관측값(Sequential Observation)을 처리한다. 이러한 구조는 시간적 정보 모델링(Temporal Information Modeling)을 지원하지만, 서로 다른 시퀀스 위치(Sequence Position)에 대한 연산의 동시 실행(Concurrent Execution)을 제한한다.

제한된 병렬화(Limited Parallelization)의 근본적인 원인은 연속적인 은닉 상태(Hidden State) 사이의 의존성(Dependency)에 있다. 각 시간 단계(Time Step)에서 순환 모델은 현재 입력(Current Input)과 이전 시간 단계에서 생성된 은닉 상태를 이용하여 새로운 은닉 표현(Hidden Representation)을 계산한다. 결과적으로 이후 관측값과 관련된 연산은 일반적으로 필요한 과거 상태(Historical State)가 사용 가능한 상태가 되기 전까지 완료될 수 없다.

이러한 순차적 의존성(Sequential Dependency)은 입력 시퀀스(Input Sequence)의 길이에 따라 증가하는 연산 임계 경로(Computational Critical Path)를 형성한다. T개의 시간 단계를 처리하는 전통적인 비선형 순환 신경망(Nonlinear Recurrent Network)의 순전파 연산(Forward Computation)은 일반적으로 T개의 연속적인 순환 전이(Recurrent Transition)를 요구한다. 개별 행렬 연산(Matrix Operation)이 병렬로 실행되더라도 이러한 전이의 시간적 순서(Temporal Ordering)는 전체 실행 속도(Execution Speed)에 근본적인 제약을 부과한다.

병렬화 한계는 연산 복잡도(Computational Complexity)와 구분되어야 한다. 연산 복잡도는 알고리즘(Algorithm)을 실행하는 데 필요한 전체 산술 연산량(Arithmetic Workload)을 설명하는 반면, 병렬화(Parallelization)는 이러한 연산 중 얼마나 많은 부분을 동시에 수행할 수 있는지를 결정한다. 상대적으로 낮은 연산 복잡도를 가진 아키텍처라도 연산이 긴 의존성 사슬(Dependency Chain)로 구성되어 있다면 낮은 실행 성능(Execution Performance)을 나타낼 수 있다.

현대의 그래픽 처리 장치(Graphics Processing Unit, GPU)와 특수 인공지능 가속기(AI Accelerator)는 다수의 독립적인 수학적 연산(Mathematical Operation)을 동시에 실행하도록 설계된다. 이러한 장치의 연산 효율성(Computational Efficiency)은 수많은 처리 장치(Processing Unit)에 충분한 작업량(Workload)을 지속적으로 제공하는 능력에 의존한다. 순환 아키텍처(Recurrent Architecture)는 각 시간 단계에서 가용 하드웨어 자원(Hardware Resource)을 완전히 활용하기에 충분한 독립적 연산(Independent Operation)을 항상 제공할 수 있는 것은 아니며, 특히 작은 배치(Small Batch)를 처리할 때 이러한 문제가 두드러진다.

전통적인 순환 모델은 여러 연산 차원(Computational Dimension)에 대한 병렬화를 지원한다. 배치(Batch) 내부에서 여러 독립적인 시퀀스(Independent Sequence)를 동시에 처리할 수 있으며, 행렬 곱셈 연산(Matrix Multiplication Operation)은 입력 특징(Input Feature)과 은닉 상태 차원(Hidden-State Dimension)에 대한 병렬성(Parallelism)을 활용할 수 있다. 그럼에도 불구하고 이러한 형태의 병렬화는 개별 시퀀스 내부에서 연속적인 시간 단계 사이에 존재하는 순차적 의존성을 제거하지 못한다.

배치 수준 병렬화(Batch-Level Parallelization)는 순환 모델의 처리량(Throughput)을 향상시키기 위한 가장 일반적인 전략 중 하나이다. 여러 독립적인 시퀀스를 동시에 처리함으로써 모델은 더 큰 규모의 행렬 연산을 수행하고 가속기 활용률(Accelerator Utilization)을 증가시킬 수 있다. 그러나 배치 크기(Batch Size)를 증가시키면 추가적인 활성값 메모리(Activation Memory)가 필요하며, 개별 데이터 스트림(Individual Data Stream), 엄격한 지연시간 요구사항(Latency Requirement), 제한된 하드웨어 자원을 가진 응용 분야에서는 실용적이지 않을 수 있다.

특징 수준 병렬화(Feature-Level Parallelization)는 순환 모델이 행렬 곱셈(Matrix Multiplication)과 요소별 연산(Element-Wise Operation)을 여러 연산 장치(Computational Unit)에 분산할 수 있도록 한다. LSTM 및 GRU 아키텍처에서는 여러 게이트 연산(Gate Computation)을 더 큰 행렬 연산으로 결합할 수도 있다. 이러한 최적화(Optimization)는 개별 시간 단계 내부의 연산 효율성을 향상시키지만, 연속적인 순환 상태 전이(Recurrent State Transition) 사이의 의존성을 독립적으로 해결할 수는 없다.

특정 입력 의존적 연산(Input-Dependent Computation)은 순환 상태 처리(Recurrent State Processing)가 시작되기 전에 병렬로 수행될 수 있다. 예를 들어, 전체 시퀀스에 걸쳐 입력 관측값(Input Observation)에 적용되는 선형 변환(Linear Transformation)은 동시에 계산될 수 있다. 그 결과로 생성된 표현은 각 시간 단계에서 순환 상태 변환(Recurrent State Transformation)과 결합될 수 있다. 이러한 전략은 순차적 연산 작업량(Sequential Workload)을 감소시키지만 순환 의존성(Recurrent Dependency) 자체를 제거하지는 않는다.

시간적 병렬화(Temporal Parallelization)의 한계는 시간 역전파(Backpropagation Through Time, BPTT) 과정에서 특히 명확하게 나타난다. 학습(Training) 과정에서 기울기(Gradient)는 순전파(Forward Pass) 과정에서 생성된 순환 상태 전이를 역방향으로 통과해야 한다. 따라서 전통적인 BPTT는 역방향 순차적 의존성(Reverse Sequential Dependency)을 발생시키며, 기울기 계산(Gradient Computation)과 관련된 임계 경로(Critical Path)를 더욱 증가시키고 동시 실행의 기회를 제한한다.

매개변수 기울기(Parameter Gradient)는 병렬 축소 연산(Parallel Reduction Operation)을 통해 누적될 수 있지만, 중간 은닉 상태 기울기(Intermediate Hidden-State Gradient)의 계산은 일반적으로 이후 시간 단계에서 전파되는 기울기에 의존한다. 결과적으로 병렬 기울기 누적(Parallel Gradient Accumulation)은 순환 역전파(Recurrent Backpropagation)의 순차적 구조를 제거할 수 없다. 이러한 구분은 최적화된 기울기 계산(Optimized Gradient Computation)만으로 순환 모델 학습 병목(Recurrent Training Bottleneck)을 완전히 해결할 수 없는 이유를 설명한다.

적층 순환 아키텍처(Stacked Recurrent Architecture)는 네트워크 계층(Network Layer) 사이에 추가적인 의존성을 발생시킨다. 각 순환 계층(Recurrent Layer)은 자체적인 시간적 상태 전이(Temporal State Transition)를 유지하면서 이전 계층에서 생성된 표현을 입력으로 받는다. 계층과 시간 단계에 걸친 특정 연산은 동시에 실행되도록 스케줄링(Scheduling)할 수 있지만, 수직적 의존성(Vertical Dependency)과 시간적 의존성(Temporal Dependency)의 결합은 실행 스케줄링(Execution Scheduling)을 복잡하게 만들고 단순한 병렬화(Straightforward Parallelization)를 제한한다.

양방향 순환 신경망(Bidirectional Recurrent Neural Network, Bidirectional RNN)은 부분적 병렬화(Partial Parallelization)의 또 다른 사례를 제공한다. 순방향 순환 분기(Forward Recurrent Branch)와 역방향 순환 분기(Backward Recurrent Branch)는 사용 가능한 입력 시퀀스를 독립적으로 처리할 수 있으므로 두 방향 사이의 동시 실행이 가능할 수 있다. 그러나 각 분기는 자체적인 순차적 의존성을 유지하며, 양방향 처리(Bidirectional Processing)는 일반적으로 미래 관측값(Future Observation)에 대한 접근을 요구하므로 인과적 스트리밍 응용 분야(Causal Streaming Application)에 대한 적합성이 제한된다.

가변 길이 시퀀스(Variable-Length Sequence)는 순환 모델의 학습 배치(Training Batch) 내부에서 병렬 실행을 더욱 복잡하게 만든다. 시퀀스의 길이가 서로 다르면 짧은 시퀀스는 가장 긴 시퀀스의 길이와 일치시키기 위해 패딩(Padding)을 요구할 수 있다. 이러한 구성은 불필요한 연산(Unnecessary Computation)과 불균등한 작업량(Uneven Workload)을 발생시킬 수 있다. 시퀀스 길이 사이의 차이가 증가함에 따라 의미 있는 관측값(Meaningful Observation)이 아닌 패딩된 위치(Padded Position)에 할당되는 연산 자원(Computational Resource)의 비율이 증가할 수 있다.

길이 기반 버킷팅(Length-Based Bucketing)과 시퀀스 패킹(Sequence Packing)은 불필요한 패딩 연산(Padding Operation)을 감소시킴으로써 병렬화 효율성(Parallelization Efficiency)을 향상시킬 수 있다. 유사한 길이의 시퀀스를 그룹화하면 더욱 균일한 연산 작업량(Uniform Computational Workload)을 구성할 수 있으며, 지원되는 패킹 메커니즘(Packing Mechanism)은 순환 모델 구현(Recurrent Implementation)이 유효하지 않은 위치(Invalid Position)를 건너뛸 수 있도록 한다. 그럼에도 불구하고 불규칙한 배치 구조(Irregular Batch Structure)와 동적인 시퀀스 길이(Dynamic Sequence Length)는 추가적인 스케줄링 및 메모리 관리 오버헤드(Memory Management Overhead)를 발생시킬 수 있다.

분산 학습(Distributed Training)은 여러 GPU 또는 연산 노드(Computational Node)에 순환 모델의 작업량을 분산하여 병렬화할 수 있는 기회를 제공한다. 데이터 병렬화(Data Parallelism)는 독립적인 학습 배치를 여러 장치에 분산하는 반면, 모델 병렬화(Model Parallelism)는 모델 구성요소(Model Component) 또는 매개변수 연산(Parameter Operation)을 분산한다. 그러나 이러한 전략은 주로 작업량 분산(Workload Distribution)을 해결하며, 개별 순환 시퀀스 내부에 존재하는 시간적 의존성을 본질적으로 제거하지는 못한다.

파이프라인 병렬화(Pipeline Parallelism)는 서로 다른 네트워크 계층을 여러 처리 장치에 분산하고 독립적인 마이크로배치(Microbatch)를 사용하여 실행을 중첩할 수 있도록 한다. 이러한 기법은 심층 순환 아키텍처(Deep Recurrent Architecture)의 자원 활용률(Resource Utilization)을 향상시킬 수 있지만, 순차적 상태 의존성(Sequential State Dependency)과 통신 요구사항(Communication Requirement)은 유휴 구간(Idle Period)을 발생시킬 수 있다. 결과적인 효율성은 작업량 균형(Workload Balance), 마이크로배치 스케줄링(Microbatch Scheduling), 통신 대역폭(Communication Bandwidth)에 따라 달라진다.

병렬화 한계는 자기회귀 시퀀스 생성(Autoregressive Sequence Generation)에도 영향을 미친다. 순환 인코더-디코더 아키텍처(Recurrent Encoder-Decoder Architecture)에서 생성된 각 토큰(Token)은 이후 디코딩 단계(Decoding Step)의 입력으로 사용될 수 있다. 미래 출력(Future Output)이 이전에 생성된 예측값(Previously Generated Prediction)에 의존하므로 전체 출력 시퀀스(Output Sequence)를 일반적으로 동시에 생성할 수 없다. 이러한 의존성은 생성되는 토큰의 수에 따라 증가하는 추론 지연시간(Inference Latency)을 발생시킨다.

실시간 산업 응용 분야(Real-Time Industrial Application)에서 병렬화 한계는 운영 응답성(Operational Responsiveness)에 직접적인 영향을 미칠 수 있다. 로봇 제어(Robotic Control), 고주파 센서 모니터링(High-Frequency Sensor Monitoring), 음성 처리(Speech Processing), 예지보전 시스템(Predictive Maintenance System)은 엄격한 시간 제약(Timing Constraint) 내에서 연속적인 예측(Continuous Prediction)을 요구할 수 있다. 순환 연산이 입력되는 관측값의 속도를 따라가지 못하면 처리 지연(Processing Delay)이 누적되어 후속 작업(Downstream Operation)의 신뢰성(Reliability)을 저하시킬 수 있다.

그러나 순차적 연산(Sequential Computation)이 반드시 순환 아키텍처를 스트리밍 환경(Streaming Environment)에 부적합하게 만드는 것은 아니다. 관측값이 개별적으로 입력되는 경우 미래 입력(Future Input)은 아직 병렬 처리를 위해 사용할 수 없는 상태이다. 경량 순환 모델(Compact Recurrent Model)은 지속적인 은닉 상태(Persistent Hidden State)를 점진적으로 갱신함으로써 과거 관측값에 대한 반복적인 연산을 방지할 수 있다. 이러한 조건에서 순환 처리(Recurrent Processing)는 지연시간(Latency)과 메모리 특성(Memory Characteristic) 측면에서 유리한 성능을 제공할 수 있다.

하드웨어 특화 최적화(Hardware-Specific Optimization)는 제한된 시간적 병렬화(Restricted Temporal Parallelization)의 실질적인 영향을 부분적으로 완화할 수 있다. 융합 순환 커널(Fused Recurrent Kernel)은 여러 행렬 변환(Matrix Transformation), 게이트 연산, 요소별 연산을 효율적인 실행 단위(Execution Unit)로 결합한다. 이러한 구현은 커널 실행 오버헤드(Kernel Launch Overhead), 동기화 요구사항(Synchronization Requirement), 중간 메모리 전송(Intermediate Memory Transfer)을 감소시켜 순환 의존성을 근본적으로 변경하지 않고도 하드웨어 활용률(Hardware Utilization)을 향상시킨다.

혼합 정밀도 연산(Mixed-Precision Computation)과 양자화(Quantization)는 산술 연산 비용(Arithmetic Cost)과 메모리 대역폭 요구사항(Memory Bandwidth Requirement)을 감소시킴으로써 순환 모델의 실행 효율성(Recurrent Execution Efficiency)을 더욱 향상시킬 수 있다. 이러한 기법은 이를 지원하는 하드웨어 가속기(Hardware Accelerator)가 주어진 시간 간격(Time Interval) 내에서 더 많은 연산을 수행할 수 있도록 한다. 그럼에도 불구하고 개별 순환 전이의 실행 속도를 향상시키는 것이 의존적인 상태 갱신(Dependent State Update)을 정해진 시간적 순서에 따라 완료해야 한다는 요구사항을 제거하지는 않는다.

어텐션 메커니즘(Attention Mechanism)은 순차적 상태 전파(Sequential State Propagation)에 대한 의존성을 감소시킴으로써 시퀀스 모델링(Sequence Modeling)에 대한 대안적인 접근 방식(Alternative Approach)을 제공한다. 과거 정보(Historical Information)를 연속적인 은닉 상태를 통해서만 전달하는 대신, 어텐션(Attention)은 시퀀스 표현(Sequence Representation) 사이의 직접적인 상호작용(Direct Interaction)을 가능하게 한다. 이러한 구조적 변화(Structural Change)는 여러 시퀀스 위치에 대한 병렬 연산(Parallel Computation)의 기회를 제공하고 시간적으로 멀리 떨어진 문맥 정보(Distant Contextual Information)에 대한 접근성을 향상시킨다.

트랜스포머 아키텍처(Transformer Architecture)는 셀프 어텐션(Self-Attention)을 주요 시퀀스 처리 메커니즘(Sequence Processing Mechanism)으로 사용함으로써 이러한 원리를 활용한다. 학습 과정에서 쿼리(Query), 키(Key), 값(Value) 표현은 여러 시퀀스 위치에 대해 동시에 계산될 수 있다. 이후 어텐션 상호작용(Attention Interaction)은 고도로 최적화된 행렬 연산을 사용하여 계산될 수 있으며, 이를 통해 현대적인 병렬 처리 하드웨어(Parallel Processing Hardware)는 훨씬 더 큰 규모의 독립적인 연산 작업량을 처리할 수 있다.

인과적 어텐션(Causal Attention)은 전체 학습 시퀀스(Training Sequence)가 사용 가능한 경우 병렬 학습(Parallel Training)을 방해하지 않는다. 어텐션 마스크(Attention Mask)는 각 위치가 미래 정보(Future Information)에 접근하는 것을 제한하지만, 여러 위치에 대한 연산은 여전히 동시에 수행될 수 있다. 이러한 인과적 정보 접근(Causal Information Access)과 순차적 연산 실행(Sequential Computational Execution) 사이의 구분은 전통적인 순환 신경망과 비교할 때 중요한 아키텍처적 장점(Architectural Advantage)을 나타낸다.

그럼에도 불구하고 트랜스포머 아키텍처는 모든 병렬화 한계를 제거하지는 못한다. 자기회귀 트랜스포머 추론(Autoregressive Transformer Inference)은 각각의 새로운 예측이 이전에 생성된 출력에 의존하므로 일반적으로 순차적 토큰 생성(Sequential Token Generation)을 요구한다. 키-값 캐싱(Key-Value Caching, KV Caching)은 과거 토큰(Historical Token)과 관련된 반복적인 연산을 감소시키지만, 연속적인 생성 단계(Generation Step) 사이의 순차적 의존성을 그 자체로 제거하지는 못한다.

표준 완전 셀프 어텐션(Full Self-Attention)은 일반적으로 시퀀스 길이(Sequence Length)의 제곱에 비례하여 증가하는 연산 비용(Computational Cost)을 발생시킨다. 어텐션 기반 아키텍처(Attention-Based Architecture)는 학습 과정에서 더욱 높은 수준의 시간적 병렬화를 제공하지만, 매우 긴 시퀀스(Extremely Long Sequence)를 처리할 때 전체 산술 연산량(Total Arithmetic Workload)이 상당히 증가할 수 있다. 따라서 더 높은 병렬화 능력(Parallelization Capability)이 모든 작업 부하(Workload) 또는 하드웨어 구성(Hardware Configuration)에서 우수한 연산 효율성을 자동으로 보장하는 것은 아니다.

시간적 합성곱 신경망(Temporal Convolutional Network, TCN)은 시간적 위치(Temporal Position)에 걸쳐 합성곱 필터(Convolutional Filter)를 적용함으로써 또 다른 대안을 제공한다. 전통적인 순환 상태 전이와 달리 개별 계층 내부의 합성곱 연산(Convolutional Operation)은 일반적으로 사용 가능한 시퀀스 전반에 걸쳐 동시에 계산될 수 있다. 팽창 합성곱(Dilated Convolution)은 네트워크 깊이(Network Depth)를 비례적으로 증가시키지 않고도 시간적 수용 영역(Temporal Receptive Field)을 확장할 수 있다.

특정 구조화된 상태 공간 모델(Structured State Space Model, SSM)은 병렬 스캔(Parallel Scan) 또는 합성곱 기반 연산(Convolution-Based Computation)을 지원하는 수학적 정식화(Mathematical Formulation)를 통해 순차적 처리 한계(Sequential Processing Limitation)를 해결한다. 이러한 아키텍처는 학습 과정에서 병렬 처리를 활용하는 동시에 스트리밍 추론(Streaming Inference) 과정에서 효율적인 순환 상태 갱신(Recurrent State Update)을 유지할 수 있다. 이러한 장점은 기반 상태 전이 정식화(State Transition Formulation), 구현 품질(Implementation Quality), 하드웨어 지원(Hardware Support)에 따라 달라진다.

병렬화 효율성을 평가하려면 이론적 연산 복잡도(Theoretical Computational Complexity)에만 의존하는 대신 실제 실행 특성(Practical Execution Characteristic)을 검토해야 한다. 학습 처리량(Training Throughput), 추론 지연시간, 가속기 활용률, 병렬 가속비(Parallel Speedup), 메모리 대역폭(Memory Bandwidth), 동기화 오버헤드(Synchronization Overhead)는 중요한 평가 차원(Evaluation Dimension)을 제공한다. 실험에서는 동등한 작업 부하(Equivalent Workload)를 기준으로 서로 다른 시퀀스 길이, 배치 크기, 하드웨어 구성, 수치 정밀도 설정(Numerical Precision Setting)을 비교해야 한다.

궁극적으로 전통적인 시퀀스 모델의 병렬화 한계는 주로 순환 상태 전이 내부에 내재된 순차적 의존성에서 발생한다. 배치 처리(Batch Processing), 최적화된 커널(Optimized Kernel), 분산 학습, 하드웨어 가속(Hardware Acceleration)은 실행 성능을 향상시킬 수 있지만, 이러한 아키텍처적 의존성(Architectural Dependency)을 완전히 제거할 수는 없다. 이러한 차이를 이해하는 것은 연산 병목(Computational Bottleneck)의 실제 원인을 식별하는 데 필수적이다.

전통적인 순환 아키텍처에서 어텐션 메커니즘, 시간적 합성곱(Temporal Convolution), 고급 상태 공간 모델(Advanced State Space Model)로의 전환은 병렬화 가능한 시퀀스 연산(Parallelizable Sequence Computation)의 중요성이 증가하고 있음을 반영한다. 효과적인 아키텍처 선택(Architecture Selection)은 시간적 모델링 능력(Temporal Modeling Capability), 연산 복잡도, 병렬화 효율성, 메모리 사용량(Memory Consumption), 실시간 추론 요구사항(Real-Time Inference Requirement) 사이의 균형을 요구한다. 적절한 해결책은 대상 응용 분야(Target Application)의 운영 특성(Operational Characteristic)에 따라 달라진다.

## 06.04 Scaling Issues

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

확장성 문제(Scaling Issues)는 전통적인 시퀀스 모델(Conventional Sequence Model)의 개발과 배포에서 중요한 과제이다. 시퀀스 길이(Sequence Length), 데이터셋 크기(Dataset Size), 모델 차원(Model Dimension), 운영 복잡성(Operational Complexity)이 증가함에 따라 순환 아키텍처(Recurrent Architecture)는 연산 효율성(Computational Efficiency), 메모리 사용량(Memory Consumption), 학습 안정성(Training Stability), 하드웨어 활용률(Hardware Utilization) 측면에서 한계에 직면하는 경우가 많다. 이러한 과제는 RNN, LSTM, GRU가 대규모 언어 처리(Large-Scale Language Processing), 장기 예측(Long-Horizon Forecasting), 산업 모니터링(Industrial Monitoring), 실시간 로봇 시스템(Real-Time Robotic System)에 적용될 때 특히 중요해진다.

시퀀스 모델의 확장성(Scalability)은 문제의 크기와 복잡성이 증가하더라도 허용 가능한 연산 성능(Computational Performance), 예측 정확도(Predictive Accuracy), 운영 신뢰성(Operational Reliability)을 유지하는 능력을 의미한다. 확장성은 모델 매개변수(Model Parameter)의 수를 증가시키는 것에만 국한되지 않는다. 더 긴 시퀀스 처리, 더 큰 배치 지원, 추가 입력 특징(Input Feature) 처리, 더욱 복잡한 시간적 의존성(Temporal Dependency) 수용, 분산 연산 환경(Distributed Computational Environment)에서의 운영도 포함한다.

근본적인 확장성 과제 중 하나는 순환 연산(Recurrent Computation)의 순차적 구조(Sequential Structure)에서 비롯된다. 각 은닉 상태(Hidden State)는 이전 시간 단계에서 생성된 상태에 의존하므로 입력 시퀀스 전체에 걸쳐 연산 의존성(Computational Dependency)이 형성된다. 시퀀스 길이가 증가하면 순환 전이(Recurrent Transition)의 수가 비례하여 증가하고 순차적 실행 경로(Sequential Execution Path)도 길어진다. 결과적으로 학습 및 추론 지연시간(Training and Inference Latency)이 상당히 증가할 수 있다.

순환 모델의 표현 용량(Representational Capacity)을 향상시키기 위한 일반적인 방법은 은닉 상태 차원(Hidden-State Dimensionality)을 증가시키는 것이다. 더 큰 은닉 상태는 과거 관측값(Historical Observation)에 대한 더 많은 정보를 인코딩하고 복잡한 시간적 관계(Temporal Relationship)를 포착할 수 있다. 그러나 순환 연산은 일반적으로 은닉 상태 차원에 대해 대략 이차적으로 증가하는 행렬 연산(Matrix Operation)을 포함한다. 따라서 은닉 차원을 두 배로 증가시키면 주요 연산 작업량(Computational Workload)이 두 배보다 훨씬 더 크게 증가할 수 있다.

매개변수 수(Parameter Count)의 증가 역시 모델 확장성에 영향을 미친다. 입력 차원이 D이고 은닉 차원이 H인 전통적인 순환 계층(Recurrent Layer)의 매개변수 수는 편향 항(Bias Term)을 제외하거나 단순화하면 대략 DH + H²에 비례한다. 따라서 입력 차원과 은닉 차원을 동시에 증가시키면 모델 크기(Model Size)가 상당히 커질 수 있다. LSTM 및 GRU와 같은 게이트 기반 아키텍처(Gated Architecture)는 여러 변환을 수행하므로 학습 가능한 매개변수(Trainable Parameter)의 수가 더욱 증가한다.

심층 순환 아키텍처(Deep Recurrent Architecture)는 또 다른 확장성 복잡성(Scaling Complexity)을 발생시킨다. 여러 순환 계층을 적층하면 서로 다른 계층이 각기 다른 추상화 수준(Abstraction Level)에서 패턴을 학습할 수 있으므로 계층적 시간 표현(Hierarchical Temporal Representation)을 향상시킬 수 있다. 하위 계층(Lower Layer)은 국소적인 시간적 특성(Local Temporal Characteristic)을 포착하고, 상위 계층(Higher Layer)은 더욱 복잡한 순차적 관계(Sequential Relationship)를 표현할 수 있다. 그러나 계층이 추가될 때마다 연산 요구사항, 활성값 메모리(Activation Memory), 최적화 난이도(Optimization Difficulty)가 증가한다.

네트워크 깊이(Network Depth)와 시퀀스 길이 사이의 상호작용은 특히 중요하다. 심층 순환 신경망은 각 계층 내부에서 순차적 의존성을 처리하는 동시에 계층 사이에서 표현을 전달해야 한다. 이러한 결합은 전체 의존적 연산(Dependent Operation)의 수를 증가시키고 어려운 최적화 조건(Optimization Condition)을 형성할 수 있다. 따라서 단순히 네트워크 깊이를 증가시키는 것만으로 성능 향상(Performance Improvement)이 보장되지는 않으며, 오히려 한계 효용(Diminishing Returns)이 발생할 수 있다.

메모리 사용량(Memory Consumption)은 순환 모델 학습에서 주요 확장성 제약(Scaling Constraint)이 된다. 시간 역전파(Backpropagation Through Time, BPTT)는 기울기 계산(Gradient Computation)을 위해 중간 활성값(Intermediate Activation)과 은닉 상태를 저장하거나 재구성해야 한다. 시퀀스 길이, 배치 크기(Batch Size), 은닉 차원, 네트워크 깊이가 증가하면 학습에 필요한 메모리 용량도 빠르게 증가할 수 있다. 따라서 대규모 모델은 연산 능력을 완전히 활용하기도 전에 사용 가능한 GPU 메모리(GPU Memory)를 초과할 수 있다.

활성값 메모리(Activation Memory)는 전체 메모리 요구사항(Overall Memory Requirement)의 일부에 불과하다. 모델 매개변수, 기울기(Gradient), 옵티마이저 상태(Optimizer State), 임시 텐서(Temporary Tensor), 통신 버퍼(Communication Buffer)도 메모리 자원을 소비한다. Adam과 같은 적응형 옵티마이저(Adaptive Optimizer)는 학습 가능한 각 매개변수에 대해 추가적인 통계 정보를 유지하므로 기본 경사 하강법(Basic Gradient Descent)보다 더 많은 메모리를 요구한다. 이러한 비용은 여러 계층과 큰 은닉 차원을 가진 순환 모델에서 더욱 중요해진다.

긴 시퀀스는 시간 단계의 수에 따라 메모리 요구사항이 일반적으로 증가하기 때문에 추가적인 과제를 발생시킨다. 수천 개의 관측값을 처리하는 모델은 학습 과정에서 상당한 수의 중간 상태를 유지해야 할 수 있다. 배치 크기를 줄이면 메모리 사용량을 제어하는 데 도움이 되지만, 하드웨어 활용률이 감소하고 데이터셋을 처리하는 데 필요한 학습 반복 횟수(Training Iteration)가 증가할 수 있다.

절단 시간 역전파(Truncated Backpropagation Through Time, TBPTT)는 긴 시퀀스 학습을 관리하기 위한 전략 중 하나이다. 전체 시퀀스에 걸쳐 기울기를 계산하는 대신 모델은 더 짧은 시간적 구간(Temporal Segment)을 처리하고 기울기 전파를 사전에 정의된 간격으로 제한한다. 이를 통해 최대 메모리 사용량(Peak Memory Consumption)과 연산 요구사항을 감소시킬 수 있다. 그러나 절단 윈도우(Truncation Window)를 넘어서는 의존성에 대한 직접적인 기울기 기반 학습(Gradient-Based Learning)이 제한되므로 확장성과 장기 시간 학습(Long-Term Temporal Learning) 사이에 절충 관계(Trade-Off)가 발생한다.

분산 학습(Distributed Training)은 순환 모델의 확장을 위한 또 다른 접근 방식을 제공한다. 데이터 병렬화(Data Parallelism)는 독립적인 배치를 여러 GPU 또는 연산 노드(Computational Node)에 분산하여 여러 장치가 동시에 모델 최적화(Model Optimization)에 참여할 수 있도록 한다. 모델 매개변수와 기울기는 통신 연산(Communication Operation)을 통해 동기화되며, 이를 통해 사용 가능한 하드웨어 자원 전체에 학습 작업량(Training Workload)을 분산할 수 있다.

그러나 분산 순환 학습(Distributed Recurrent Training)이 장치 수에 비례하는 선형 확장(Linear Scaling)을 자동으로 달성하는 것은 아니다. 통신 오버헤드(Communication Overhead), 기울기 동기화(Gradient Synchronization), 작업량 불균형(Workload Imbalance), 메모리 관리(Memory Management)는 추가 가속기의 이점을 감소시킬 수 있다. 또한 여러 장치에 배치를 분산하더라도 개별 시퀀스 내부의 시간적 의존성은 여전히 존재한다. 따라서 순환 연산의 순차적 특성은 전체 확장 효율성(Scaling Efficiency)을 계속 제한한다.

모델 병렬화(Model Parallelism)는 대규모 순환 계층 또는 모델 구성요소(Model Component)를 여러 GPU에 분산할 수 있다. 이러한 접근 방식은 단일 장치가 필요한 매개변수 수 또는 활성값 메모리를 수용할 수 없을 때 유용하다. 그러나 순환 연산을 분할하면 연속적인 시간 단계마다 장치 사이의 통신이 발생한다. 통신 지연시간(Communication Latency)이 로컬 연산(Local Computation)에 비해 상당히 커지면 분산 아키텍처가 적절하게 최적화된 단일 장치 구현보다 성능이 저하될 수 있다.

시퀀스 병렬화(Sequence Parallelism)는 시퀀스의 서로 다른 시간적 구간에 걸쳐 연산을 분산하는 것을 시도한다. 그러나 전통적인 순환 모델은 각 위치의 은닉 상태가 이전 상태에 의존하기 때문에 본질적인 어려움에 직면한다. 따라서 시퀀스를 독립적인 시간적 구간으로 분할하려면 경계 상태(Boundary State)의 통신 또는 근사화(Approximation)가 필요하다. 이러한 의존성은 실행 스케줄링(Execution Scheduling)을 복잡하게 만들고 단순한 시간적 분할(Temporal Partitioning)의 효율성을 감소시킨다.

데이터 확장성(Data Scalability) 역시 순환 모델의 성능에 영향을 미친다. 데이터셋 크기를 증가시키면 시간적 변동(Temporal Variation), 희귀 사건(Rare Event), 복잡한 의존성(Complex Dependency)에 대한 더 많은 사례를 확보할 수 있다. 그러나 더 큰 데이터셋을 처리하려면 추가적인 저장 용량(Storage Capacity), 전처리 시간(Preprocessing Time), 데이터 전송 대역폭(Data Transfer Bandwidth), 학습 반복 횟수가 필요하다. 따라서 대규모 모델 학습 중 입력 처리(Input Processing)가 병목(Bottleneck)이 되는 것을 방지하려면 효율적인 데이터 파이프라인(Data Pipeline)이 필수적이다.

데이터 다양성(Dataset Diversity)도 동일하게 중요하다. 데이터셋이 반복적인 시퀀스를 포함하거나 중요한 운영 조건(Operating Condition)을 충분히 표현하지 못한다면 데이터셋 크기가 크다고 해서 반드시 일반화 성능(Generalization Performance)이 향상되는 것은 아니다. 대규모 시퀀스 모델은 시간적 분포 변화(Temporal Distribution Shift), 샘플링 주파수(Sampling Frequency)의 변화, 누락된 관측값(Missing Observation), 학습 환경과 배포 환경 사이의 차이를 고려해야 한다. 데이터 품질(Data Quality)을 향상시키지 않고 데이터 양(Data Volume)만 확장하면 의미 있는 성능 향상 없이 연산 비용만 증가할 수 있다.

순환 모델을 더 큰 데이터셋으로 확장할수록 최적화 안정성(Optimization Stability)이 더욱 중요해진다. 심층 순환 구조(Deep Recurrent Structure), 큰 은닉 차원, 긴 시간적 의존성은 어려운 기울기 분포(Gradient Distribution)를 형성할 수 있다. 소규모 모델에서 효과적이었던 학습률(Learning Rate)이 대규모 구성에서는 적합하지 않을 수 있다. 기울기 클리핑(Gradient Clipping), 정규화(Normalization), 신중한 초기화(Careful Initialization), 적응형 최적화 방법(Adaptive Optimization Method)은 안정성을 향상시킬 수 있지만, 실제 확장 조건(Scaling Condition)에서 그 효과를 검증해야 한다.

모델 용량(Model Capacity)과 일반화(Generalization) 사이의 관계도 신중하게 고려해야 한다. 매개변수 수를 증가시키면 복잡한 순차적 패턴(Sequential Pattern)을 표현하는 능력이 향상될 수 있지만, 학습 데이터가 부족하거나 적절하게 분포되어 있지 않으면 과적합(Overfitting)의 위험도 증가할 수 있다. 정규화(Regularization), 드롭아웃(Dropout), 가중치 감쇠(Weight Decay), 적절한 검증 전략(Validation Strategy)은 이러한 위험을 제어하는 데 도움이 된다. 그러나 대규모 모델은 일반적으로 적합한 학습 구성을 식별하기 위해 더욱 체계적인 실험을 요구한다.

추론 확장(Inference Scaling)은 학습 과정에서 발생하는 문제와는 다른 과제를 도입한다. 순환 모델은 대규모 배치를 사용하여 효율적으로 학습될 수 있지만, 실제 운영 시스템(Production System)은 개별 시퀀스 또는 연속적인 스트림(Continuous Stream)을 처리하는 경우가 많다. 은닉 상태는 입력되는 각 관측값에 대해 갱신되어야 하며, 시스템은 여러 동시 사용자(Concurrent User), 장치(Device), 센서 채널(Sensor Channel)을 관리하면서 지연시간 제약(Latency Constraint)을 충족해야 한다.

스트리밍 응용 분야(Streaming Application)에서는 상태 관리(State Management)가 중요한 확장성 요소가 된다. 각각의 활성 시퀀스(Active Sequence)는 별도의 은닉 상태를 요구할 수 있으며, LSTM 모델은 추가적으로 셀 상태(Cell State)도 유지해야 한다. 수천 개의 장치 또는 독립적인 데이터 스트림을 동시에 처리할 경우 전체 메모리 요구사항(Aggregate Memory Requirement)이 상당히 증가할 수 있다. 따라서 대규모 배포(Scale Deployment)를 위해서는 효율적인 상태 저장(State Storage), 배치 처리(Batching), 스케줄링(Scheduling), 복구 메커니즘(Recovery Mechanism)이 필요하다.

실시간 시스템(Real-Time System)은 연산 처리량(Computational Throughput)이 입력되는 데이터 속도와 일치해야 한다는 추가적인 제약을 가진다. 관측값이 모델의 처리 속도보다 빠르게 입력되면 대기열(Queue)이 증가하고 예측 지연(Prediction Delay)이 누적될 수 있다. 하드웨어 자원을 증가시키면 처리량을 향상시킬 수 있지만, 순환 아키텍처의 순차적 처리 요구사항(Sequential Processing Requirement)을 반드시 제거하는 것은 아니다. 시스템 수준 최적화(System-Level Optimization)는 모델 실행, 데이터 수집(Data Ingestion), 통신(Communication), 후속 처리(Downstream Processing)를 함께 고려해야 한다.

확장성 과제는 로봇공학(Robotics)과 산업용 인공지능(Industrial AI)에서 특히 명확하게 나타난다. 로봇 플릿(Robotic Fleet)은 각각 연속적인 센서 관측 스트림(Sensor Observation Stream)을 생성하는 수많은 자율 장치(Autonomous Unit)로 구성될 수 있다. 이러한 스트림을 처리하려면 로컬 추론(Local Inference), 네트워크 통신(Network Communication), 과거 상태 관리(Historical State Management), 중앙 집중식 조정(Centralized Coordination)이 결합되어야 한다. 단일 장치에서 우수한 성능을 보이는 순환 모델도 전체 플릿에 배포되면 메모리, 지연시간, 동기화 제약(Synchronization Constraint)에 직면할 수 있다.

엣지 배포(Edge Deployment)는 연산 자원이 전력, 열적 한계(Thermal Limit), 메모리 용량, 물리적 크기에 의해 제한되는 경우가 많기 때문에 다른 형태의 확장성 문제를 발생시킨다. 순환 모델의 차원을 증가시키면 예측 성능을 향상시킬 수 있지만 임베디드 프로세서(Embedded Processor)에서의 배포가 현실적으로 어려워질 수 있다. 모델 압축(Model Compression), 양자화(Quantization), 가지치기(Pruning), 경량 순환 아키텍처(Lightweight Recurrent Architecture)는 허용 가능한 예측 품질(Prediction Quality)을 유지하면서 자원 요구사항을 감소시킬 수 있다.

클라우드 기반 배포(Cloud-Based Deployment)는 더 큰 연산 자원에 접근할 수 있도록 하지만 네트워크 지연시간(Network Latency), 통신 비용(Communication Cost), 인프라 복잡성(Infrastructure Complexity)을 발생시킨다. 분산 시퀀스 처리 시스템(Distributed Sequence Processing System)은 데이터 수집, 모델 실행(Model Execution), 상태 지속성(State Persistence), 예측 전달(Prediction Delivery)을 조정해야 한다. 즉각적인 응답이 필요한 응용 분야에서는 모든 관측값을 원격 서버로 전송하는 것보다 초기 순환 추론을 로컬에서 수행하고 선별된 정보만 클라우드로 전송하는 방식이 더 효과적일 수 있다.

또 다른 중요한 확장성 문제는 연산량 증가와 예측 성능 향상 사이의 관계이다. 시퀀스 길이, 은닉 차원, 네트워크 깊이를 증가시킨다고 해서 정확도가 비례적으로 향상되는 것은 아니다. 추가적인 매개변수 또는 과거 관측값이 제한적인 새로운 정보만 제공하는 경우 모델은 성능 포화(Performance Saturation)에 도달할 수 있다. 이러한 한계 효용을 식별하는 것은 인프라 비용(Infrastructure Cost)을 제어하고 효율적인 아키텍처를 선택하는 데 필수적이다.

어텐션 기반 아키텍처(Attention-Based Architecture)의 등장은 전통적인 순환 모델의 확장성 한계에 대한 중요한 대응을 반영한다. 트랜스포머(Transformer)는 어텐션 메커니즘(Attention Mechanism)을 통해 시퀀스 위치 사이의 상호작용을 가능하게 하며 학습 과정에서 광범위한 병렬 연산(Parallel Computation)을 지원한다. 이러한 접근 방식은 순환 상태 전이와 관련된 순차적 의존성을 감소시키지만, 표준 완전 셀프 어텐션(Standard Full Self-Attention)은 시퀀스 길이에 대해 이차적인 연산 및 메모리 비용(Quadratic Computational and Memory Cost)을 발생시킨다.

효율적인 어텐션 메커니즘(Efficient Attention Mechanism)은 희소 어텐션(Sparse Attention), 국소 어텐션(Local Attention), 선형 어텐션 근사(Linear Attention Approximation), 기타 최적화된 정식화(Optimized Formulation)를 통해 이러한 비용을 감소시키고자 한다. 이러한 접근 방식은 긴 문맥 모델링(Long-Context Modeling)의 확장성을 향상시킬 수 있지만, 연산 복잡도, 정보 접근성, 예측 정확도 사이에서 서로 다른 절충 관계를 가진다. 적절한 방법은 대상 시퀀스 처리 작업(Target Sequence-Processing Task)의 구조와 요구사항에 따라 달라진다.

시간적 합성곱 신경망(Temporal Convolutional Network, TCN)과 상태 공간 모델(State Space Model, SSM)은 시퀀스 처리를 확장하기 위한 추가적인 아키텍처 대안을 제공한다. TCN은 병렬 합성곱 연산(Parallel Convolutional Computation)과 팽창 수용 영역(Dilated Receptive Field)을 활용하며, 구조화된 SSM은 특수한 수학적 정식화(Mathematical Formulation)를 통해 효율적인 시퀀스 처리를 지원할 수 있다. 이러한 아키텍처는 시퀀스 모델링이 반드시 전통적인 순환 상태 전이(Conventional Recurrent State Transition)를 요구하지 않는다는 점을 보여준다.

확장성 평가는 모델 크기(Model Size), 시퀀스 길이, 데이터 양(Data Volume), 연산 자원(Computational Resource), 예측 성능 사이의 전체적인 관계를 고려해야 한다. 주요 측정 항목에는 학습 처리량(Training Throughput), 추론 지연시간(Inference Latency), 최대 GPU 메모리(Peak GPU Memory), 가속기 활용률(Accelerator Utilization), 통신 오버헤드, 에너지 소비(Energy Consumption), 서로 다른 시간적 범위(Temporal Horizon)에 대한 정확도가 포함된다. 이러한 측정은 재현 가능한 실험 조건(Reproducible Experimental Condition)에서 수행되어야 한다.

실용적인 확장 전략(Practical Scaling Strategy)은 모델 크기를 최대화하는 대신 명확하게 정의된 대상 작업 부하(Target Workload)에서 시작해야 한다. 엔지니어는 예상 시퀀스 길이, 관측 빈도(Observation Frequency), 동시 데이터 스트림 수(Number of Concurrent Streams), 예측 마감시간(Prediction Deadline), 하드웨어 용량(Hardware Capacity), 허용 가능한 정확도 요구사항(Acceptable Accuracy Requirement)을 식별해야 한다. 이러한 제약은 모델 차원 증가, 연산 분산, 데이터 파이프라인 최적화, 다른 시퀀스 아키텍처 채택 중 어떤 접근 방식이 적절한지 결정하는 기반을 제공한다.

궁극적으로 전통적인 시퀀스 모델의 확장성 문제는 순차적 연산(Sequential Computation), 제한된 병렬화(Limited Parallelization), 증가하는 메모리 요구사항(Increasing Memory Requirement), 최적화 복잡성(Optimization Complexity), 배포 제약(Deployment Constraint) 사이의 상호작용에서 발생한다. 더 큰 모델과 추가적인 하드웨어는 특정 성능 요소를 향상시킬 수 있지만, 순환 아키텍처의 구조적 한계(Structural Limitation)를 독립적으로 제거할 수는 없다. 따라서 효과적인 확장을 위해서는 아키텍처, 알고리즘, 하드웨어, 시스템 수준의 통합적인 최적화(Coordinated Optimization)가 필요하다.

시퀀스 모델링의 장기적인 발전은 신뢰할 수 있는 시간적 이해(Temporal Understanding)를 유지하면서 연산 확장성(Computational Scalability)을 향상시키는 아키텍처의 개발에 달려 있다. 순환 신경망은 경량 스트리밍 응용 분야(Compact Streaming Application)에서 여전히 중요한 가치를 가지며, 어텐션 기반 모델(Attention-Based Model), 시간적 합성곱(Temporal Convolution), 상태 공간 아키텍처(State Space Architecture)는 더욱 크고 복잡한 작업 부하를 처리하기 위한 대안적인 접근 방식을 제공한다. 핵심 엔지니어링 목표(Core Engineering Objective)는 응용 요구사항(Application Requirement)이 증가함에 따라 모델 용량, 시간적 의존성 모델링, 연산 효율성, 운영 신뢰성 사이의 균형을 유지하는 것이다.

## 06.05 Data Inefficiency

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

데이터 비효율성(Data Inefficiency)은 제한적이거나 잡음이 많거나 적절하게 분포되지 않은 데이터셋으로부터 복잡한 시간적 의존성(Temporal Dependency)을 학습할 때 특히 중요하게 나타나는 전통적인 시퀀스 모델(Conventional Sequence Model)의 한계이다. 순환 신경망(Recurrent Neural Network, RNN), 장단기 메모리(Long Short-Term Memory, LSTM), 게이트 순환 유닛(Gated Recurrent Unit, GRU)은 순차적 관측값(Sequential Observation)으로부터 패턴을 추출하도록 설계되었지만, 학습 효과(Learning Effectiveness)는 사용 가능한 학습 데이터의 양, 품질, 다양성, 시간적 구조에 크게 의존한다.

개별 관측값을 상대적으로 독립적인 샘플로 취급할 수 있는 단순 분류 작업(Simple Classification Task)과 달리, 시퀀스 모델링(Sequence Modeling)은 시간에 걸친 관측값 사이의 관계를 보존해야 한다. 하나의 학습 샘플(Training Example)은 여러 시간 단계(Time Step)에 분산된 정보를 포함할 수 있으며, 개별 관측값의 중요성은 주변 문맥(Context)에 따라 달라질 수 있다. 결과적으로 학습에 실제로 활용할 수 있는 정보의 양(Effective Information)은 데이터셋에 나타나는 전체 관측값 수보다 상당히 적을 수 있다.

데이터 비효율성의 근본적인 원인 중 하나는 연속적인 관측값 사이의 강한 시간적 상관관계(Temporal Correlation)이다. 많은 실제 시퀀스에서 인접한 시간 단계는 유사한 정보를 포함한다. 물리적 프로세스, 사용자 행동, 환경 조건은 일반적으로 연속적으로 변화하기 때문이다. 데이터셋에 수백만 개의 관측값이 포함되어 있더라도 상당수의 관측값은 인접한 시간 단계에 이미 표현된 정보 외에 제한적인 추가 정보만 제공할 수 있다.

이러한 시간적 중복성(Temporal Redundancy)은 전체 관측값 수와 실질적으로 독립적인 학습 샘플의 수 사이에 차이를 발생시킨다. 높은 상관관계를 가진 시퀀스를 독립적인 샘플로 취급하면 겉으로 보이는 데이터셋 크기가 실제 학습 경험의 다양성(Diversity of Learning Experience)을 과대평가할 수 있다. 결과적으로 순차적 데이터의 양을 증가시키더라도 모델의 일반화 성능(Generalization Performance)이 비례하여 향상되는 것은 아니다.

슬라이딩 윈도우 샘플링(Sliding-Window Sampling)은 연속적인 시계열 데이터(Continuous Time-Series Data)로부터 학습 샘플을 구성하기 위해 자주 사용된다. 고정된 길이의 윈도우(Window)를 원본 시퀀스 전체에 걸쳐 이동시키면서 여러 개의 중첩된 하위 시퀀스(Overlapping Subsequence)를 생성한다. 이러한 접근 방식은 사용 가능한 학습 샘플의 수를 증가시키지만, 인접한 윈도우는 대부분의 관측값을 공유하는 경우가 많다. 결과적으로 생성된 샘플은 높은 상관관계를 가질 수 있으며, 전체 샘플 수가 나타내는 것보다 적은 독립적인 정보를 제공할 수 있다.

학습 윈도우 사이의 중첩(Overlap)은 데이터셋을 잘못 분할할 때 데이터 누출(Data Leakage)을 발생시킬 수도 있다. 동일한 원본 시퀀스에서 생성된 인접 윈도우를 무작위로 학습 및 검증 하위 집합(Training and Validation Subset)에 배정하면 검증 데이터에 학습 과정에서 이미 접한 관측값과 거의 동일한 정보가 포함될 수 있다. 이는 지나치게 낙관적인 평가 결과(Overly Optimistic Evaluation Result)를 생성하고 실제 일반화 성능이 우수하다는 잘못된 인상을 줄 수 있다.

보다 신뢰할 수 있는 평가 전략(Reliable Evaluation Strategy)은 시간적 순서(Temporal Order), 기록 세션(Recording Session), 물리적 장치(Physical Device), 운영 조건(Operating Condition), 독립적인 시퀀스 출처(Independent Sequence Source)를 기준으로 데이터를 분리한다. 예측 작업(Forecasting Task)에서는 일반적으로 학습 관측값이 검증 및 테스트 관측값보다 시간적으로 앞서야 한다. 이러한 분리는 모델이 이미 접한 정보를 단순히 인식하는 것이 아니라 미래의 시간적 패턴(Future Temporal Pattern)에 일반화할 수 있는지를 보다 현실적으로 평가한다.

데이터 비효율성의 또 다른 중요한 원인은 제한된 학습 시퀀스로부터 장기 의존성(Long-Term Dependency)을 학습하기 어렵다는 점이다. 특정 관측값은 상당한 시간적 지연(Temporal Delay) 이후의 예측에 영향을 미칠 수 있지만, 학습 데이터셋에는 이러한 관계를 보여주는 사례가 충분하지 않을 수 있다. 이러한 상황에서 모델은 시간적으로 멀리 떨어진 사건을 연결하는 학습 신호(Learning Signal)를 상대적으로 적게 받으므로 의미 있는 장거리 의존성(Long-Range Dependency)을 발견하기 어려워진다.

중요한 사건이 드물게 발생할 때 이러한 문제는 더욱 심각해진다. 산업 장비 고장(Industrial Equipment Failure), 비정상적인 로봇 상호작용(Unusual Robotic Interaction), 희귀한 환경 교란(Rare Environmental Disturbance), 예외적인 금융 사건(Exceptional Financial Event)은 전체 관측값에서 매우 작은 비율만 차지할 수 있다. 정상적인 운영 조건(Normal Operating Condition)이 대부분을 차지하는 데이터로 학습된 모델은 일반적인 시간적 패턴(Common Temporal Pattern)은 효과적으로 학습하면서도 드물지만 운영상 중요한 사건을 인식하지 못할 수 있다.

클래스 불균형(Class Imbalance)과 시간적 불균형(Temporal Imbalance)은 밀접하게 관련되어 있지만 서로 구별되는 과제이다. 클래스 불균형은 특정 목표 범주(Target Category)가 다른 범주보다 훨씬 적게 나타나는 현상인 반면, 시간적 불균형은 중요한 사건이 시간에 따라 불균등하게 분포하는 현상을 의미한다. 시퀀스 데이터셋은 전체적으로 균형 잡힌 레이블(Label)을 포함하더라도 특정 사건 전이(Event Transition), 비정상적인 지속시간(Unusual Duration), 중요한 시간적 문맥(Temporal Context)에 대한 사례가 충분하지 않을 수 있다.

희귀 사건 학습(Rare-Event Learning)은 단순히 학습 시퀀스의 수를 증가시키는 것만으로 해결되지 않는다. 추가 데이터에는 관련 사건 패턴뿐 아니라 사건 이전의 조건, 시간적 전개(Temporal Evolution), 결과에 대한 대표성 있는 사례가 포함되어야 한다. 이러한 문맥 정보(Contextual Information)가 없다면 모델은 개별 사건의 특징(Event Signature)은 인식하더라도 해당 사건을 의미 있게 만드는 순차적 전개(Sequential Development)를 이해하지 못할 수 있다.

데이터 품질(Data Quality) 역시 시퀀스 학습 효율성(Sequence Learning Efficiency)에 중요한 역할을 한다. 실제 시계열 데이터셋에는 측정 잡음(Measurement Noise), 누락된 관측값(Missing Observation), 센서 고장(Sensor Failure), 일관되지 않은 타임스탬프(Inconsistent Timestamp), 불규칙한 샘플링 간격(Irregular Sampling Interval)이 자주 포함된다. 이러한 불완전성은 의미 있는 시간적 관계를 모호하게 만들고 모델 최적화(Model Optimization)를 방해하는 인위적인 패턴을 도입할 수 있다.

측정값 사이의 시간적 간격이 중요한 정보를 담고 있을 때 누락된 관측값은 특히 문제가 된다. 누락된 값을 0 또는 단순 평균(Simple Average)으로 대체하면 실제 물리적 프로세스를 반영하지 않는 인위적인 전이(Artificial Transition)가 발생할 수 있다. 응용 분야에 따라 보간법(Interpolation), 순방향 채우기(Forward Filling), 결측 표시자(Missingness Indicator), 모델 기반 대체(Model-Based Imputation), 경과 시간(Elapsed Time)의 명시적 표현 등이 더 적절한 접근 방식이 될 수 있다.

불규칙한 샘플링(Irregular Sampling)은 일반적으로 관측값을 이산적인 순차적 단계(Discrete Sequential Step)로 처리하는 전통적인 순환 모델에 또 다른 과제를 발생시킨다. 연속적인 관측값 사이의 실제 시간 간격이 달라지는 경우 모든 전이를 동일하게 취급하면 시퀀스의 시간적 해석(Temporal Interpretation)이 왜곡될 수 있다. 수 밀리초 간격으로 분리된 두 관측값의 관계는 수 시간 간격으로 분리된 관측값의 관계와 근본적으로 다를 수 있다.

시간 인식 순환 모델(Time-Aware Recurrent Model)은 경과 시간 정보를 입력 표현(Input Representation) 또는 상태 갱신 메커니즘(State-Update Mechanism)에 통합하여 이러한 문제를 부분적으로 해결할 수 있다. 그러나 추가적인 시간적 특징(Temporal Feature)을 도입한다고 해서 누락된 데이터, 측정 불확실성(Measurement Uncertainty), 일관되지 않은 관측 빈도(Observation Frequency)의 영향이 자동으로 해결되는 것은 아니다. 시간 정보의 품질과 신뢰성은 여전히 학습 효과를 결정하는 중요한 요소이다.

학습 데이터 분포(Training Data Distribution)에 대한 시퀀스 모델의 민감성 역시 데이터 비효율성에 기여한다. 모델은 일반적으로 학습 시퀀스에 포함된 통계적 관계(Statistical Relationship)를 학습한다. 배포 조건(Deployment Condition)이 학습 분포(Training Distribution)와 크게 달라지면 이전에 학습된 시간적 패턴의 신뢰성이 저하될 수 있다. 운영 조건, 환경 특성(Environmental Characteristic), 사용자 행동(User Behavior), 센서 보정(Sensor Calibration), 장비 구성(Equipment Configuration)의 변화는 모두 시간적 분포 변화(Temporal Distribution Shift)를 발생시킬 수 있다.

개념 드리프트(Concept Drift)는 입력 관측값과 목표 결과(Target Outcome) 사이의 통계적 관계가 시간에 따라 변화하는 현상이다. 예를 들어 산업 모니터링(Industrial Monitoring)에서는 장비 노후화(Equipment Aging), 부품 교체(Component Replacement), 공정 변경(Process Modification), 운영 부하(Operating Load)의 변화가 센서 신호와 고장 확률(Failure Probability) 사이의 관계를 변화시킬 수 있다. 과거 조건을 기반으로 학습된 모델은 시스템의 내부 조건이 변화함에 따라 점진적으로 예측 정확도(Predictive Accuracy)를 잃을 수 있다.

개념 드리프트는 순환 모델이 학습된 표현에 따라 과거 관측값을 요약하는 내부 은닉 상태(Internal Hidden State)를 유지하기 때문에 특히 어려운 문제가 된다. 환경이 변화하면 이러한 표현은 더 이상 현재 운영 조건을 적절하게 설명하지 못할 수 있다. 지속적인 평가(Continuous Evaluation), 주기적인 재학습(Periodic Retraining), 적응형 학습(Adaptive Learning), 신중하게 관리되는 상태 초기화(State Initialization)는 변화하는 데이터 분포에서 성능을 유지하는 데 도움이 될 수 있다.

데이터 비효율성은 전통적인 순환 아키텍처가 서로 다른 작업 사이에서 이미 학습한 정보를 재사용하는 능력이 제한적이라는 점과도 관련된다. 하나의 시퀀스 예측 문제를 위해 학습된 모델은 다른 작업에 유용한 표현을 학습할 수 있지만, 이러한 지식을 전이하는 과정이 항상 간단한 것은 아니다. 입력 특성(Input Characteristic), 시간적 해상도(Temporal Resolution), 목표 정의(Target Definition), 운영 환경이 달라지면 상당한 추가 학습이 필요할 수 있다.

전이 학습(Transfer Learning)은 더 크거나 대표성이 높은 데이터셋으로부터 학습된 매개변수로 시퀀스 모델을 초기화함으로써 특정 작업에 필요한 데이터의 양을 감소시킬 수 있다. 사전 학습(Pretraining)을 통해 모델은 특정 응용 분야에 맞게 조정되기 전에 일반적인 시간적 표현(General Temporal Representation)을 개발할 수 있다. 그러나 전이된 표현의 유용성은 시간적 구조와 통계적 특성을 포함하여 소스 도메인(Source Domain)과 대상 도메인(Target Domain) 사이의 유사성에 따라 달라진다.

자기지도 학습(Self-Supervised Learning)은 데이터 효율성을 향상시키기 위한 또 다른 접근 방식을 제공한다. 수작업으로 레이블링된 시퀀스에만 의존하는 대신 모델은 예측(Prediction), 재구성(Reconstruction), 대조 학습(Contrastive Learning), 시간적 일관성(Temporal Consistency) 목표를 통해 레이블이 없는 관측값으로부터 학습할 수 있다. 예를 들어 모델은 과거 문맥으로부터 미래 관측값을 예측하거나 시퀀스의 마스킹된 구간(Masked Segment)을 재구성할 수 있다. 이러한 목표는 모든 관측값에 명시적인 레이블을 부여하지 않고도 학습 신호를 제공한다.

대조 학습(Contrastive Learning)은 유사하거나 문맥적으로 관련된 시퀀스 구간(Sequence Segment)이 서로 호환되는 임베딩(Embedding)을 갖도록 유도하고 관련성이 낮은 구간과 구별함으로써 시간적 표현(Temporal Representation)을 향상시킬 수 있다. 이러한 접근 방식은 레이블이 없는 대규모 순차적 데이터(Unlabeled Sequential Data)를 활용하고 비용이 많이 드는 수작업 어노테이션(Manual Annotation)에 대한 의존성을 감소시킬 수 있다. 그러나 대조 학습의 품질은 양성 및 음성 샘플(Positive and Negative Example)을 어떻게 구성하는지, 그리고 결과적인 표현이 의미 있는 시간적 구조를 포착하는지에 따라 달라진다.

합성 데이터 생성(Synthetic Data Generation)은 실제 순차적 관측값을 수집하기 어렵거나 비용이 많이 드는 경우에 또 다른 가능한 해결책을 제공한다. 시뮬레이션 환경(Simulated Environment)은 다양한 운영 조건, 희귀 사건, 센서 구성(Sensor Configuration), 경계 사례(Boundary Case)를 포함하는 시퀀스를 생성할 수 있다. 합성 시퀀스는 실제 환경에서 위험하거나 비정상적인 사건의 사례를 수집하기 어려운 로봇공학, 산업 자동화(Industrial Automation), 자율 시스템(Autonomous System)에서 특히 유용하다.

그러나 합성 데이터가 자동으로 일반화 성능을 향상시키는 것은 아니다. 시뮬레이션 시퀀스에는 비현실적인 시간적 상관관계(Unrealistic Temporal Correlation), 단순화된 물리적 상호작용(Simplified Physical Interaction), 실제 환경 교란(Real Environmental Disturbance)에 대한 불완전한 표현이 포함될 수 있다. 모델이 근본적인 물리적 프로세스 대신 시뮬레이션에 특화된 패턴을 학습하면 실제 환경에 배포되었을 때 성능이 저하될 수 있다. 따라서 합성 데이터는 대표성 있는 실제 관측값(Representative Real Observation)과 비교하여 검증되어야 한다.

데이터 증강(Data Augmentation)은 원본 관측값의 핵심적인 의미를 보존하는 변환을 통해 사용 가능한 학습 시퀀스의 다양성을 향상시킬 수 있다. 응용 분야에 따라 시간적 자르기(Temporal Cropping), 제어된 시간 왜곡(Controlled Time Warping), 잡음 주입(Noise Injection), 스케일링(Scaling), 적절한 구간의 순열(Permutation), 주파수 영역 변환(Frequency-Domain Transformation) 등이 포함될 수 있다. 이러한 기법은 모델이 중요하지 않은 변동에 지나치게 민감해지는 것을 방지하는 데 도움이 된다.

그럼에도 불구하고 시퀀스 증강(Sequence Augmentation)은 많은 이미지 기반 증강 기법보다 더 신중하게 적용해야 한다. 시간적 순서(Temporal Order)는 핵심적인 의미 정보를 포함하는 경우가 많으며, 수학적으로 타당해 보이는 변환도 실제 시퀀스의 의미를 훼손할 수 있다. 시퀀스를 역순으로 변경하거나 관측값을 무작위로 재배열하거나 샘플링 간격을 변경하면 더 이상 물리적으로 유효한 동작을 나타내지 않는 샘플이 생성될 수 있다.

데이터 증강의 효과는 모델이 학습해야 하는 불변성(Invariance)에 따라 달라진다. 예를 들어 일반적인 움직임 패턴을 인식하는 것이 목표라면 센서 진폭(Sensor Amplitude)의 적당한 변화는 허용될 수 있다. 그러나 신호 크기(Signal Magnitude)가 장비 열화(Equipment Degradation)를 직접적으로 나타내는 산업 이상 탐지(Industrial Anomaly Detection)에서는 진폭 변화가 허용되지 않을 수 있다. 따라서 증강 전략은 목표 작업의 물리적 의미와 운영상 의미(Operational Meaning)를 반영해야 한다.

레이블링 비용(Labeling Cost)은 데이터 비효율성의 또 다른 주요 차원이다. 순차적 데이터 어노테이션(Sequential Data Annotation)은 개별 관측값에 독립적으로 레이블을 부여하기 어려운 경우가 많기 때문에 일반적으로 도메인 전문성(Domain Expertise)을 요구한다. 어노테이터(Annotator)는 사건의 시작, 지속시간, 전이, 종료를 식별하기 위해 확장된 시간적 문맥(Extended Temporal Context)을 검토해야 할 수 있다. 이로 인해 시퀀스 레이블링(Sequence Labeling)은 비용과 시간이 많이 소요된다.

산업 응용 분야에서 비정상적인 동작(Abnormal Behavior)을 식별하려면 머신러닝 엔지니어와 숙련된 장비 운영자(Experienced Equipment Operator) 사이의 협력이 필요할 수 있다. 센서 패턴만으로는 특정 시퀀스가 정상적인 변동(Normal Variation), 초기 열화(Early Degradation), 실제 고장(Actual Fault)을 나타내는지 명확하게 구분하지 못할 수 있다. 불완전하거나 일관되지 않은 어노테이션은 학습 과정에 추가적인 불확실성을 도입하고 사용 가능한 데이터의 효율성을 감소시킬 수 있다.

약지도 학습(Weak Supervision)과 준지도 학습(Semi-Supervised Learning)은 어노테이션 요구사항을 줄이는 데 도움이 될 수 있다. 약지도 학습은 규칙(Rule), 휴리스틱(Heuristic), 기존 모니터링 시스템(Existing Monitoring System), 도메인 지식(Domain Knowledge)으로 생성된 근사 레이블(Approximate Label)을 사용한다. 준지도 학습은 소규모의 레이블 데이터셋과 대규모의 레이블이 없는 시퀀스 집합을 결합한다. 이러한 접근 방식은 비용이 많이 드는 수작업 어노테이션에 대한 의존성을 줄이면서 실질적인 학습 데이터셋을 확장할 수 있다.

능동 학습(Active Learning)은 사람이 어노테이션할 가장 유익한 시퀀스를 선택함으로써 상호 보완적인 전략을 제공한다. 관측값에 무작위로 레이블을 부여하는 대신 모델은 불확실하거나 비정상적이거나 잠재적으로 중요한 샘플을 식별하고 전문가의 검토를 요청한다. 이는 전문가의 작업 시간이 제한된 상황에서 어노테이션 효율성을 향상시킬 수 있다. 다만 선택 전략이 유사한 샘플을 반복적으로 선택하면서 충분히 표현되지 않은 운영 조건을 간과하지 않도록 주의해야 한다.

시퀀스 길이와 데이터 효율성 사이의 관계도 신중하게 고려해야 한다. 더 긴 시퀀스는 추가적인 문맥 정보를 포함하지만, 관련성이 낮은 관측값, 중복 패턴, 추가적인 잡음을 포함할 수도 있다. 지나치게 긴 입력 시퀀스를 받는 모델은 예측 목표에 거의 기여하지 않는 과거 정보를 처리하는 데 연산 자원을 소비할 수 있다.

따라서 적절한 시간적 문맥 윈도우(Temporal Context Window)를 선택하는 것은 중요한 모델링 결정(Modeling Decision)이다. 짧은 윈도우는 관련된 과거 의존성을 누락할 수 있는 반면, 지나치게 긴 윈도우는 최적화 난이도를 증가시키고 유용한 정보의 집중도를 낮출 수 있다. 최적의 문맥 길이(Optimal Context Length)는 물리적 프로세스, 예측 범위(Prediction Horizon), 샘플링 주파수, 목표 사건의 시간적 특성에 따라 달라진다.

다중 스케일 시간 모델링(Multi-Scale Temporal Modeling)은 단기 패턴과 장기 패턴을 별도로 표현함으로써 사용 가능한 순차적 정보를 더욱 효율적으로 활용할 수 있다. 국소 특징(Local Feature)은 빠른 변동을 포착할 수 있으며, 더 넓은 시간적 표현(Broader Temporal Representation)은 점진적인 추세와 반복적인 동작을 설명할 수 있다. 이러한 접근 방식은 하나의 순환 표현이 모든 관련 시간적 특성을 동시에 유지해야 하는 부담을 감소시킬 수 있다.

데이터 효율성(Data Efficiency)은 연산 효율성(Computational Efficiency)과 관련하여 함께 고려되어야 한다. 더 큰 데이터셋으로 학습하려면 더 많은 최적화 단계, 메모리 자원, 처리 시간이 필요하다. 많은 학습 시퀀스가 높은 수준의 중복 정보를 제공한다면 데이터셋 크기를 증가시키더라도 예측 성능의 상응하는 향상 없이 인프라 비용(Infrastructure Cost)만 증가할 수 있다. 따라서 효과적인 데이터 선택(Data Selection)은 연산 능력을 증가시키는 것만큼 중요할 수 있다.

데이터 효율성의 실질적인 평가는 학습 데이터의 양이 변화함에 따라 모델 성능이 어떻게 달라지는지를 검토해야 한다. 학습 곡선(Learning Curve)은 추가 데이터가 지속적으로 정확도를 향상시키는지 또는 성능이 정체 상태(Plateau)에 도달했는지를 보여줄 수 있다. 또한 실험에서는 레이블 가용성(Label Availability), 시간적 다양성(Temporal Diversity), 시퀀스 길이, 분포 변화 수준이 서로 다른 조건에서 성능을 비교해야 한다.

산업용 인공지능(Industrial AI)과 로봇공학(Robotics)에서 데이터 효율성은 배포 비용(Deployment Cost)과 개발 시간(Development Time)에 직접적인 영향을 미친다. 물리적 장비, 로봇 플랫폼(Robotic Platform), 생산 환경(Production Environment)으로부터 대표성 있는 센서 시퀀스를 수집하려면 상당한 엔지니어링 작업이 필요할 수 있다. 제한된 관측값으로부터 효과적으로 학습할 수 있는 모델은 데이터 수집, 어노테이션, 검증, 시스템 시운전(System Commissioning)에 필요한 시간을 줄일 수 있다.

궁극적으로 전통적인 시퀀스 모델의 데이터 비효율성은 시간적 중복성, 희귀 사건의 제한적인 표현, 어노테이션 비용, 데이터 품질 문제, 분포 변화, 장기 의존성 학습의 어려움에서 비롯된다. 이러한 과제를 해결하려면 단순히 더 큰 데이터셋을 수집하는 것 이상의 접근이 필요하다. 효과적인 해결책은 대표성 있는 데이터 수집(Representative Data Acquisition), 신중한 시간적 검증(Temporal Validation), 데이터 증강, 전이 학습, 자기지도 학습, 능동 학습, 지속적인 모니터링(Continuous Monitoring)을 결합한다.

데이터 효율적인 시퀀스 모델링 시스템(Data-Efficient Sequence Modeling System)의 개발은 순차적 관측값을 수집하는 데 비용이 많이 들거나 데이터가 불완전하거나 지속적으로 변화하는 실제 인공지능 응용 분야(Practical AI Application)에 필수적이다. 핵심 목표는 신뢰할 수 있는 시간적 표현과 일반화 성능을 유지하면서 모든 학습 시퀀스로부터 추출하는 유용한 정보의 양을 극대화하는 것이다. 이를 위해서는 데이터 품질, 시간적 구조, 학습 방법론, 배포 조건을 전체 시퀀스 모델링 프로세스(Sequence Modeling Process)의 상호 연결된 구성요소로 다루어야 한다.

## 06.06 Transition to Attention

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

순환 시퀀스 모델(Recurrent Sequence Model)에서 어텐션 기반 아키텍처(Attention-Based Architecture)로의 전환은 현대 인공지능(Artificial Intelligence) 발전에서 가장 중요한 변화 중 하나이다. 전통적인 순환 신경망(Recurrent Neural Network, RNN), 장단기 메모리(Long Short-Term Memory, LSTM), 게이트 순환 유닛(Gated Recurrent Unit, GRU)은 순차적 데이터 처리(Sequential Data Processing)의 중요한 기반을 마련했다. 그러나 장거리 의존성(Long-Range Dependency) 학습, 연산 병렬화(Computational Parallelization), 메모리 표현(Memory Representation), 대규모 학습(Large-Scale Training)에서 나타나는 한계는 대안적인 아키텍처의 개발을 촉진했다. 어텐션 메커니즘(Attention Mechanism)은 시퀀스 전체의 관계를 표현하는 근본적으로 다른 접근 방식을 제공했다.

전통적인 순환 아키텍처(Traditional Recurrent Architecture)는 연속적인 은닉 상태 변환(Hidden-State Transformation)을 통해 시퀀스를 처리한다. 각 관측값(Observation)은 이전에 접한 정보를 요약하는 점진적인 내부 표현(Internal Representation)에 기여한다. 이러한 접근 방식은 시간적 데이터(Temporal Data)를 자연스럽게 처리할 수 있지만, 순차적인 연산 의존성(Sequential Computational Dependency)을 발생시킨다. 시퀀스가 길고 복잡해질수록 관련 있는 과거 정보를 보존하기 어려워지며, 학습과 추론에 상당한 연산 자원이 필요할 수 있다.

트랜스포머 아키텍처(Transformer Architecture) 개발의 동기는 이러한 구조적 한계를 극복하려는 요구에서 비롯되었다. 어텐션 메커니즘은 정보가 긴 순환 상태 전이(Recurrent State Transition)의 연속적인 연결을 통과하도록 요구하는 대신, 시퀀스의 서로 다른 위치 사이에 직접적인 관계를 형성할 수 있도록 한다. 이를 통해 문맥적 의존성(Contextual Dependency)을 더욱 유연하게 표현하고 학습 과정에서 병렬 연산(Parallel Computation)을 수행할 수 있는 기회를 제공한다.

어텐션 메커니즘은 고정 차원의 순환 표현(Fixed-Dimensional Recurrent Representation)이 가진 중요한 한계를 해결한다. 전통적인 인코더-디코더 아키텍처(Encoder-Decoder Architecture)에서는 인코더(Encoder)가 출력 생성에 앞서 전체 입력 시퀀스를 압축된 문맥 벡터(Context Vector) 하나로 요약해야 한다. 입력에 복잡한 의미적 관계(Semantic Relationship)나 장거리 의존성이 포함되어 있으면, 이러한 압축 표현은 정확한 생성을 위해 필요한 모든 정보를 보존하지 못할 수 있다.

어텐션은 모델이 입력 시퀀스의 서로 다른 표현에 선택적으로 접근할 수 있는 메커니즘을 도입한다. 하나의 압축된 문맥 벡터에만 의존하는 대신, 디코더(Decoder)는 각 생성 단계(Generation Step)에서 개별 인코더 출력의 관련성을 계산한다. 그 결과 생성되는 문맥 표현(Context Representation)은 현재 예측 위치(Prediction Position)에서 필요한 정보에 따라 달라진다.

어텐션의 수학적 기반(Mathematical Foundation)은 쿼리(Query), 키(Key), 값(Value)이라는 세 가지 주요 표현으로 구성된다. 쿼리는 현재 찾고 있는 정보를 나타내고, 키는 후보 정보 출처(Candidate Information Source)의 특성을 설명하며, 값은 검색할 수 있는 정보를 포함한다. 어텐션 점수(Attention Score)는 쿼리와 키를 비교하여 계산하며, 정규화된 가중치(Normalized Weight)는 개별 값이 출력 표현(Output Representation)에 얼마나 기여하는지를 결정한다.

스케일드 닷 프로덕트 어텐션(Scaled Dot-Product Attention)은 쿼리와 키의 유사도 점수(Query-Key Similarity Score)를 키 차원(Key Dimension)의 제곱근으로 나누어 이 과정의 수치적 안정성(Numerical Stability)을 향상시킨다. 스케일링이 없으면 고차원 표현은 지나치게 큰 유사도 값을 생성하여 소프트맥스 함수(Softmax Function)가 포화 영역(Saturated Region)에 진입하게 만들 수 있다. 스케일링은 더욱 안정적인 기울기(Gradient)를 유지하고 학습 과정에서 효과적인 최적화(Optimization)를 지원한다.

어텐션의 초기 도입은 순환 인코더-디코더 시스템(Recurrent Encoder-Decoder System)을 완전히 제거하지 않고도 성능을 향상시켰다. 초기 어텐션 기반 시퀀스-투-시퀀스 아키텍처(Attention-Based Sequence-to-Sequence Architecture)는 순환 인코더와 디코더에 입력 인코더 출력 중 관련 있는 정보를 동적으로 선택하는 메커니즘을 결합했다. 이 접근 방식은 디코더가 하나의 고정된 문맥 벡터에 전적으로 의존하지 않고 서로 다른 입력 위치의 정보를 검색할 수 있도록 했기 때문에 기계 번역(Machine Translation)과 기타 시퀀스 변환 작업(Sequence Transformation Task)의 성능을 크게 향상시켰다.

트랜스포머 아키텍처는 이러한 발전을 확장하여 핵심 시퀀스 처리 구조에서 전통적인 순환 연산(Conventional Recurrent Computation)을 제거했다. 일반적으로 "Attention Is All You Need"로 알려진 영향력 있는 연구에서 소개된 트랜스포머는 셀프 어텐션(Self-Attention)과 위치별 피드포워드 네트워크(Position-Wise Feed-Forward Network)를 사용하여 시퀀스 표현을 처리한다. 이러한 아키텍처의 변화는 확장 가능한 시퀀스 모델링(Scalable Sequence Modeling)을 위한 새로운 기반을 마련했다.

셀프 어텐션은 어텐션 계층(Attention Layer) 내부에서 모든 시퀀스 위치가 다른 위치와 상호작용할 수 있도록 한다. 각 입력 표현(Input Representation)은 쿼리, 키, 값 벡터로 변환되며, 어텐션 가중치(Attention Weight)는 사용 가능한 시퀀스 위치 전체에 걸쳐 계산된다. 결과적으로 생성되는 표현은 여러 문맥적 위치(Contextual Location)의 정보를 통합하여 시간적으로 또는 위치상 상당히 떨어진 요소 사이의 관계를 포착할 수 있다.

멀티헤드 어텐션(Multi-Head Attention)은 서로 다른 학습된 투영(Projection)을 사용하여 여러 어텐션 연산을 수행함으로써 이 메커니즘을 확장한다. 각 어텐션 헤드는 국소 문맥(Local Context), 장거리 의존성, 구문 구조(Syntactic Structure), 의미적 연관성(Semantic Association)과 같은 서로 다른 관계에 집중할 수 있다. 결과적인 표현을 결합하고 변환하면 단일 어텐션 연산만으로 생성하는 것보다 더욱 풍부한 문맥적 표현을 얻을 수 있다.

트랜스포머 아키텍처는 학습 과정에서 연속적인 순환 상태 갱신(Recurrent State Update)을 요구하지 않으므로 시퀀스 위치 전반에 걸쳐 연산을 병렬화할 수 있다. 대규모 행렬 연산은 현대적인 그래픽 처리 장치(Graphics Processing Unit, GPU)와 특수 인공지능 가속기(AI Accelerator)에서 효율적으로 실행될 수 있다. 이를 통해 특히 비슷한 모델링 용량(Modeling Capacity)을 가진 전통적인 순환 아키텍처와 비교할 때 많은 시퀀스 처리 작업에서 훨씬 높은 학습 처리량(Training Throughput)을 달성할 수 있다.

위치 정보(Positional Information)는 셀프 어텐션 자체가 시퀀스 요소의 순서를 본질적으로 인코딩하지 않기 때문에 필수적이다. 입력 관측값을 명시적인 시간적 순서(Temporal Sequence)에 따라 처리하는 순환 신경망과 달리, 셀프 어텐션은 입력 순서에 민감하지 않은 표현을 기반으로 연산할 수 있다. 위치 임베딩(Positional Embedding) 또는 위치 인코딩(Positional Encoding) 메커니즘은 시퀀스 위치에 대한 정보를 제공하여 모델이 본질적으로 동일한 요소라도 서로 다른 배열을 구별할 수 있도록 한다.

다양한 위치 표현 전략(Positional Representation Strategy)은 여러 시퀀스 모델링 요구사항을 지원하기 위해 개발되었다. 절대 위치 임베딩(Absolute Positional Embedding)은 특정 위치에 표현을 할당하는 반면, 상대 위치 메커니즘(Relative Positional Mechanism)은 위치 사이의 관계를 설명한다. 회전 위치 임베딩(Rotary Position Embedding, RoPE)은 위치에 따라 달라지는 회전 연산을 쿼리와 키 표현에 적용하여 위치적 관계가 어텐션 계산에 영향을 미치도록 한다. 이러한 접근 방식은 모델이 순서를 표현하고 서로 다른 시퀀스 길이로 일반화하는 방식에 영향을 미친다.

어텐션 기반 아키텍처와 순환 신경망(Recurrent Neural Network)을 비교하면 정보 전파(Information Propagation) 방식에서 중요한 차이가 나타난다. 전통적인 RNN에서는 과거 관측값의 정보가 먼 미래의 예측에 영향을 미치기 위해 연속적인 은닉 상태 변환을 통과해야 한다. 셀프 어텐션에서는 시퀀스 위치가 하나의 어텐션 계층 내에서 직접 상호작용할 수 있으므로 장거리 관계를 형성하는 데 필요한 연산 변환의 수를 줄일 수 있다.

이러한 차이는 장거리 의존성 모델링(Long-Range Dependency Modeling)에서 특히 중요하다. 순환 신경망은 기울기 소실(Vanishing Gradient), 제한된 은닉 상태 용량(Finite Hidden-State Capacity), 반복적인 정보 압축(Repeated Information Compression)으로 인해 긴 시퀀스에 걸쳐 정보를 보존하는 데 어려움을 겪을 수 있다. 어텐션 메커니즘은 과거 표현에 더욱 직접적으로 접근할 수 있도록 하여 시간적으로 멀리 떨어진 시퀀스 요소 사이의 관계를 쉽게 형성할 수 있게 한다. 그러나 어텐션이 모든 관련 의존성을 반드시 성공적으로 학습한다는 의미는 아니다.

연산 병렬화(Computational Parallelization)는 또 다른 주요 차이점이다. 전통적인 순환 신경망은 각 은닉 상태가 이전 상태에 의존하기 때문에 시간 단계(Time Step) 전반에 걸쳐 순차적인 실행이 필요하다. 트랜스포머는 학습 과정에서 여러 위치를 동시에 처리할 수 있어 가속기 활용률(Accelerator Utilization)을 향상시키고 대규모 최적화를 더욱 효율적으로 수행할 수 있다. 이러한 장점은 대규모 언어 모델(Large Language Model)과 기타 고용량 시퀀스 아키텍처의 개발에서 특히 중요했다.

그럼에도 불구하고 어텐션 기반 모델은 자체적인 연산 한계(Computational Limitation)를 도입한다. 표준 완전 셀프 어텐션(Standard Full Self-Attention)은 모든 시퀀스 위치 쌍 사이의 상호작용을 계산하므로 일반적으로 시퀀스 길이에 대해 이차적으로 증가하는 연산 및 메모리 요구사항(Computational and Memory Requirement)을 발생시킨다. 매우 긴 시퀀스에서는 어텐션 행렬(Attention Matrix)이 주요 자원 병목(Resource Bottleneck)이 될 수 있다. 따라서 병렬화의 이점은 전역 어텐션(Global Attention)의 증가하는 비용과 함께 평가되어야 한다.

순환 신경망은 특정 응용 분야에서 여전히 실용적인 장점을 가진다. 은닉 상태는 새로운 관측값이 입력될 때 점진적으로 갱신할 수 있는 압축된 표현을 제공한다. 이러한 특성은 연속 스트리밍 시스템(Continuous Streaming System), 자원이 제한된 임베디드 장치(Resource-Constrained Embedded Device), 효율적인 온라인 추론(Online Inference)이 필요한 응용 분야에서 순환 신경망을 유용하게 만든다. 순환 모델은 전체 과거 시퀀스의 표현을 다시 계산하지 않고도 새로운 관측값을 처리할 수 있다.

트랜스포머 추론(Transformer Inference)은 서로 다른 운영 특성(Operational Characteristic)을 가진다. 학습은 광범위한 병렬화를 활용할 수 있지만, 자기회귀 생성(Autoregressive Generation)은 각각의 생성 토큰이 이전에 생성된 토큰에 의존하기 때문에 일반적으로 순차적으로 진행된다. 키-값 캐싱(Key-Value Caching, KV Caching)은 이전에 계산된 어텐션 표현을 유지하여 중복 연산을 감소시키지만, 여러 시퀀스 또는 긴 문맥을 동시에 처리할 때 메모리 사용량이 상당히 증가할 수 있다.

따라서 어텐션과 순환 구조 사이의 선택은 대상 응용 분야(Target Application)의 특성에 따라 달라진다. 광범위한 문맥적 관계, 대규모 사전 학습(Large-Scale Pretraining), 높은 처리량의 병렬 처리가 필요한 작업은 트랜스포머 아키텍처의 이점을 얻는 경우가 많다. 반면 연속적인 데이터 스트림, 제한된 연산 자원, 압축된 상태 관리(Compact State Management)가 중요한 응용 분야에서는 순환 신경망 또는 하이브리드 아키텍처(Hybrid Architecture)가 여전히 유리할 수 있다.

어텐션으로의 전환은 점점 더 큰 파운데이션 모델(Foundation Model)의 개발에도 영향을 미쳤다. 대규모 언어 모델은 트랜스포머 기반 아키텍처를 사용하여 방대한 텍스트 코퍼스(Text Corpus)로부터 통계적 및 의미적 관계를 학습한다. 이러한 모델의 능력은 대규모 데이터, 모델 용량, 자기지도 학습 목표(Self-Supervised Learning Objective), 상당한 연산 자원의 상호작용에서 형성된다. 동일한 일반적인 아키텍처는 이미지 처리, 오디오 이해, 비디오 분석, 멀티모달 학습(Multimodal Learning)에도 적용되었다.

비전 트랜스포머(Vision Transformer)는 어텐션 기반 시퀀스 모델링이 전통적인 언어 응용 분야를 넘어 확장될 수 있음을 보여준다. 이미지는 패치(Patch)로 분할되고 임베딩 벡터(Embedding Vector)로 변환되어 하나의 시퀀스로 처리된다. 셀프 어텐션은 서로 다른 이미지 영역이 정보를 교환할 수 있도록 하며, 합성곱 신경망(Convolutional Neural Network, CNN)의 특징적인 계층적 국소 특징 추출(Hierarchical Local Feature Extraction)에 대한 대안적인 접근 방식을 제공한다. 하이브리드 아키텍처는 합성곱 구성요소와 어텐션 기반 구성요소를 결합하여 두 접근 방식의 상호 보완적인 장점을 활용한다.

로봇공학(Robotics)과 물리적 인공지능(Physical AI)에서 어텐션 기반 모델은 여러 센서와 시간적 관측값의 정보를 통합할 수 있는 기회를 제공한다. 로봇은 카메라 이미지, 라이다(LiDAR) 측정값, 관절 상태(Joint State), 환경 조건(Environmental Condition), 이전 행동(Previous Action)을 함께 추론해야 할 수 있다. 어텐션 메커니즘은 이러한 이질적인 정보 출처(Heterogeneous Information Source) 사이의 관계를 식별하고 특정 의사결정에 관련된 관측값을 선택적으로 강조하는 데 도움을 줄 수 있다.

비전-언어 모델(Vision-Language Model, VLM)과 비전-언어-행동 아키텍처(Vision-Language-Action, VLA)는 시각적 인식, 언어 이해, 행동 생성을 연결함으로써 이러한 능력을 확장한다. 어텐션은 서로 다른 모달리티(Modality) 사이에서 문맥 정보를 교환하기 위한 공통 메커니즘을 제공한다. 이러한 아키텍처는 명령 조건부 인식(Instruction-Conditioned Perception), 객체 기반 추론(Object-Grounded Reasoning), 작업 계획(Task Planning), 더욱 유연한 인간-로봇 상호작용(Human-Robot Interaction)을 지원할 수 있다.

시퀀스 길이와 모델 크기가 계속 증가함에 따라 효율적인 어텐션 메커니즘(Efficient Attention Mechanism)의 개발은 더욱 중요해지고 있다. 희소 어텐션(Sparse Attention)은 선택된 위치로 상호작용을 제한하며, 국소 어텐션(Local Attention)은 주변 문맥 영역에 연산을 집중한다. 선형 어텐션 근사(Linear Attention Approximation)는 어텐션 연산의 연산 복잡도를 감소시키고자 하며, 다른 접근 방식은 계층적 표현(Hierarchical Representation) 또는 압축 메모리(Compressed Memory)를 사용하여 더 긴 문맥을 지원한다.

상태 공간 모델(State Space Model, SSM)은 시퀀스 모델링의 미래에서 또 다른 중요한 방향을 나타낸다. 이러한 모델은 구조화된 수학적 상태 전이(Structured Mathematical State Transition)를 통해 시간적 동역학(Temporal Dynamics)을 설명하며, 적절한 정식화(Formulation)를 통해 효율적인 시퀀스 처리를 제공할 수 있다. Mamba와 같은 현대적인 아키텍처는 선택적 상태 공간 메커니즘(Selective State-Space Mechanism)이 입력 의존적 정보 처리(Input-Dependent Information Processing)와 효율적인 하드웨어 실행을 결합할 수 있음을 보여주며, 특정 장기 시퀀스 작업(Long-Sequence Workload)에서 전통적인 어텐션 메커니즘에 대한 대안을 제공한다.

하이브리드 아키텍처(Hybrid Architecture)는 순환 구조와 어텐션 구조 중 어느 하나도 모든 상황에서 최적이지 않기 때문에 점점 더 중요해질 수 있다. 순환 구성요소(Recurrent Component)는 효율적인 스트리밍 상태 갱신을 제공할 수 있으며, 어텐션 계층(Attention Layer)은 선택된 과거 표현 사이의 유연한 상호작용을 지원할 수 있다. 이러한 메커니즘을 결합하면 시간적 메모리(Temporal Memory), 문맥적 추론(Contextual Reasoning), 연산 효율성, 추론 지연시간(Inference Latency) 사이에서 유용한 균형을 제공할 수 있다.

시퀀스 모델링의 미래에는 더욱 명시적인 메모리 시스템(Explicit Memory System)이 포함될 가능성도 높다. 모든 관련 과거 관측값을 고정된 은닉 상태 또는 대규모 어텐션 문맥 내부에 유지하도록 요구하는 대신, 모델은 외부 메모리(External Memory), 검색 메커니즘(Retrieval Mechanism), 계층적 시간 요약(Hierarchical Temporal Summary), 지속적인 환경 표현(Persistent Environmental Representation)을 활용할 수 있다. 이러한 접근 방식은 연산 요구사항을 제어하면서 더 긴 시간 범위에 걸쳐 정보를 관리하는 데 도움을 줄 수 있다.

물리적 인공지능 응용 분야(Physical AI Application)에서 이러한 방향은 시퀀스 모델링을 월드 모델(World Model) 및 지속적인 환경 이해(Continuous Environmental Understanding)와 연결한다. 자율 시스템(Autonomous System)은 객체, 관계, 움직임, 환경 변화, 이전 상호작용에 대한 표현을 유지해야 한다. 어텐션 기반 아키텍처는 문맥적 추론을 지원하고, 순환 및 상태 공간 메커니즘(Recurrent and State-Space Mechanism)은 효율적인 시간적 갱신을 유지할 수 있다. 이러한 능력의 결합은 역동적인 물리적 환경(Dynamic Physical Environment)에서 지속적으로 해석하고 행동하는 시스템의 기반을 제공한다.

시퀀스 아키텍처가 더욱 다양해짐에 따라 평가 방법(Evaluation Method)도 발전해야 한다. 예측 정확도(Prediction Accuracy)를 중심으로 구성된 전통적인 벤치마크(Traditional Benchmark)만으로는 현대적인 시퀀스 시스템의 특성을 충분히 설명할 수 없다. 학습 처리량, 추론 지연시간, 메모리 요구사항, 장문맥 신뢰성(Long-Context Reliability), 에너지 소비, 분포 변화에 대한 강건성(Robustness to Distribution Shift), 실시간 실행(Real-Time Execution)도 함께 평가해야 한다. 아키텍처 선택은 벤치마크 순위에만 의존하지 않고 실제 운영 요구사항을 반영해야 한다.

궁극적으로 순환 신경망에서 어텐션 기반 아키텍처로의 전환은 인공지능 시스템이 순차적 정보를 표현하고 처리하는 방식의 광범위한 변화를 나타낸다. 어텐션은 순차적인 정보 전파에 대한 의존성을 감소시키고 더욱 유연한 문맥적 상호작용을 가능하게 하며, 트랜스포머는 대규모 병렬 학습을 위한 효과적인 기반을 제공한다. 그럼에도 불구하고 연산 복잡도, 메모리 사용량, 순차적인 자기회귀 추론은 여전히 중요한 고려사항이다.

미래의 시퀀스 모델링은 어텐션, 순환 연산, 합성곱, 상태 공간 연산(State-Space Computation), 외부 메모리의 상호 보완적인 통합을 통해 발전할 가능성이 높다. 가장 효과적인 아키텍처는 데이터의 시간적 구조, 요구되는 추론 능력(Reasoning Capability), 사용 가능한 연산 인프라(Computational Infrastructure), 운영 환경(Operational Environment)에 따라 달라질 것이다. 이러한 전환은 이전의 모든 아키텍처를 대체하는 것이 아니라 확장 가능하고 효율적이며 신뢰할 수 있는 지능형 시스템(Intelligent System)을 구축하기 위해 활용할 수 있는 도구의 범위를 확장하는 것이다.
