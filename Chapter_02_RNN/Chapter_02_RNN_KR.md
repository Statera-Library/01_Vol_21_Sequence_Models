**Volume 21. Sequence Model**

# 02. RNN

## 02.00 RNN Introduction

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

순환 신경망(Recurrent Neural Networks, RNNs)은 이전에 관측된 정보의 내부 표현(Internal Representation)을 유지하면서 순차 데이터(Sequential Data)를 처리하도록 설계된 기본적인 신경망 아키텍처(Neural Network Architecture)이다. 일반적으로 개별 입력을 독립적으로 처리하는 기존의 순전파 신경망(Feedforward Neural Network)과 달리, RNN은 연속적인 계산 단계(Computational Step)에 걸쳐 정보가 유지될 수 있도록 순환 연결(Recurrent Connection)을 도입한다. 이러한 메커니즘을 통해 신경망은 시간적 관계(Temporal Relationship)와 문맥적 의존성(Contextual Dependency)을 학습할 수 있다.

순차 정보(Sequential Information)는 자연 시스템(Natural System)과 인공 시스템(Artificial System) 전반에 걸쳐 나타난다. 인간의 언어는 순서가 있는 단어로 구성되며, 음성은 연속적으로 변화하는 음향 신호(Acoustic Signal)로 구성되고, 산업용 기계는 센서 측정값(Sensor Measurement)의 스트림(Stream)을 생성한다. 이러한 환경에서 특정 관측값(Observation)의 의미는 이전 관측값에 의존하는 경우가 많다. RNN은 현재 입력을 해석하는 과정에 과거 정보(Historical Information)를 통합함으로써 이러한 특성을 처리한다.

RNN의 핵심 개념은 은닉 상태(Hidden State)이다. 은닉 상태는 이전 계산 단계에서 축적된 정보를 학습된 형태로 요약한 내부 표현(Internal Representation)을 의미한다. 각 시간 단계(Time Step)에서 신경망은 새로운 입력을 수신하고 이를 이전 은닉 상태와 결합하여 갱신된 표현(Updated Representation)을 생성한다. 이렇게 갱신된 상태는 다음 시간 단계로 전달되며, 전체 시퀀스(Sequence)에 걸쳐 정보의 연속성(Continuity)을 형성한다.

순환 메커니즘(Recurrent Mechanism)은 RNN을 다층 퍼셉트론(Multilayer Perceptron, MLP) 및 기존의 합성곱 신경망(Convolutional Neural Network, CNN)과 구분하는 핵심 요소이다. 이러한 아키텍처도 고정된 크기의 순차 정보 윈도우(Window)를 처리할 수 있지만, 본질적으로 순환 내부 상태(Recurrent Internal State)를 유지하지는 않는다. RNN은 과거 문맥(Historical Context)을 계산 구조에 명시적으로 통합함으로써 각 위치에 별도의 매개변수(Parameter)를 요구하지 않고도 다양한 길이의 시퀀스를 처리할 수 있다.

RNN은 개념적으로 시간의 흐름에 따라 반복적으로 적용되는 신경망으로 이해할 수 있다. 각각의 적용 과정은 입력 시퀀스(Input Sequence) 내의 특정 위치에 대응한다. 일반적으로 동일한 가중치 행렬(Weight Matrix), 편향 매개변수(Bias Parameter), 활성화 함수(Activation Function)가 모든 시간 단계에서 재사용된다. 이러한 매개변수 공유(Parameter Sharing) 메커니즘은 학습 가능한 매개변수(Trainable Parameter)의 수를 줄이고, 신경망이 일관된 시간적 변환 규칙(Temporal Transformation Rule)을 학습하도록 유도한다.

기본적인 RNN 셀(RNN Cell)은 입력-은닉 변환(Input-to-Hidden Transformation), 은닉-은닉 변환(Hidden-to-Hidden Transformation), 비선형 활성화 함수(Nonlinear Activation Function)로 구성된다. 입력-은닉 변환은 현재 관측값에서 관련 정보를 추출하고, 은닉-은닉 변환은 이전까지 축적된 문맥 정보를 통합한다. 두 변환의 결합 결과는 활성화 함수를 통과하여 다음 은닉 상태를 생성하며, 이 상태는 출력 예측(Output Prediction)에도 활용될 수 있다.

수학적 관점(Mathematical Perspective)에서 순환 계산(Recurrent Computation)은 비선형 상태 전이 과정(Nonlinear State Transition Process)을 정의한다. 현재 은닉 상태는 현재 입력, 이전 은닉 상태, 학습된 신경망 매개변수에 의해 결정된다. 이러한 수학적 정식화(Mathematical Formulation)는 시스템의 미래 상태가 현재 상태와 외부 입력에 의존하는 고전적인 동역학 시스템(Dynamical System)과 유사하다. RNN은 학습 가능한 비선형 변환(Trainable Nonlinear Transformation)을 통해 이러한 원리를 확장한다.

RNN 아키텍처는 응용 분야의 요구사항에 따라 다양한 입력 및 출력 구성(Input and Output Configuration)을 지원한다. 다대일(Many-to-One) 구성은 전체 시퀀스를 처리하여 하나의 예측값을 생성하며, 감성 분류(Sentiment Classification)에서 일반적으로 사용된다. 다대다(Many-to-Many) 구성은 여러 시간 단계에 걸쳐 출력값을 생성하며, 시퀀스 레이블링(Sequence Labeling), 음성 처리(Speech Processing), 산업용 센서 스트림의 연속 모니터링(Continuous Monitoring)과 같은 작업을 지원한다.

RNN의 학습(Training)은 신경망이 현재 입력의 직접적인 관계뿐만 아니라 시간에 걸쳐 분포하는 의존성(Dependency)도 학습하도록 요구한다. 이러한 과정은 일반적으로 기존 역전파(Backpropagation)를 확장한 시간 역전파(Backpropagation Through Time, BPTT)를 통해 수행된다. BPTT는 개념적으로 순환 신경망을 연속적인 시간 단계에 따라 펼치고(Unrolling), 예측 오차(Prediction Error)를 계산한 후, 생성된 계산 구조(Computational Structure)를 따라 기울기(Gradient)를 역방향으로 전파한다.

BPTT 과정에서는 공유 매개변수(Shared Parameter)가 참여하는 여러 시간 단계에 걸쳐 해당 매개변수의 기울기 기여분(Gradient Contribution)이 누적된다. 이를 통해 최적화 알고리즘(Optimization Algorithm)은 순환 변환(Recurrent Transformation)이 여러 예측 결과에 미치는 영향을 고려하여 매개변수를 조정할 수 있다. 그러나 순환 변환의 반복적인 적용은 수치적 문제(Numerical Challenge)를 발생시키며, 이러한 문제는 시퀀스 길이(Sequence Length)가 증가할수록 더욱 심각해질 수 있다.

기울기 소실 문제(Vanishing Gradient Problem)는 기존 RNN의 가장 중요한 한계 중 하나이다. 기울기가 자신의 크기를 감소시키는 변환을 반복적으로 통과하면, 시간적으로 멀리 떨어진 관측값과 관련된 학습 신호(Learning Signal)가 극도로 작아질 수 있다. 결과적으로 신경망은 여러 시간 단계에 걸쳐 떨어져 있는 사건 사이의 관계를 파악하는 데 어려움을 겪게 되며, 이러한 관계가 정확한 예측에 필수적인 경우에도 충분히 학습하지 못할 수 있다.

기울기 폭발 문제(Exploding Gradient Problem)는 기울기 소실과 반대되는 수치적 상태(Numerical Condition)를 나타낸다. 반복적인 변환은 기울기의 크기를 지나치게 증폭시킬 수 있으며, 이로 인해 불안정한 매개변수 갱신(Parameter Update), 진동하는 손실값(Oscillating Loss Value), 수치적 오버플로(Numerical Overflow)가 발생할 수 있다. 이러한 문제는 성공적인 순환 학습(Recurrent Learning)이 아키텍처의 표현 용량(Architectural Capacity)뿐만 아니라 정보 전파(Information Propagation)와 기울기 전파(Gradient Propagation)의 안정성에도 의존한다는 사실을 보여준다.

기울기 클리핑(Gradient Clipping)은 순환 신경망의 학습 과정에서 지나치게 큰 기울기를 제어하기 위해 널리 사용되는 기법이다. 적절한 가중치 초기화(Weight Initialization)는 순환 변환의 초기 안정성(Initial Stability)을 개선할 수 있으며, 정규화 기법(Regularization Technique)은 과적합(Overfitting)을 줄이는 데 도움을 준다. 그러나 이러한 최적화 전략(Optimization Strategy)만으로는 기존 RNN 아키텍처에서 장기 의존성(Long-Term Dependency)을 학습하는 어려움을 완전히 제거할 수 없다.

가장 단순한 순환 신경망 아키텍처는 일반적으로 기본 순환 신경망(Vanilla RNN)이라고 한다. 기본 순환 신경망은 일반적으로 쌍곡 탄젠트(Hyperbolic Tangent, Tanh) 또는 다른 비선형 활성화 함수를 기반으로 하는 비교적 단순한 은닉 상태 갱신 메커니즘(Hidden-State Update Mechanism)을 사용한다. 시간적으로 멀리 떨어진 정보를 유지하는 능력에는 한계가 있지만, 기본 순환 신경망은 순환 계산(Recurrent Computation), 시간적 매개변수 공유(Temporal Parameter Sharing), 시퀀스 기반 학습(Sequence-Based Learning)을 이해하기 위한 중요한 교육적 기반을 제공한다.

양방향 순환 신경망(Bidirectional Recurrent Neural Network, BiRNN)은 입력 시퀀스를 순방향(Forward Direction)과 역방향(Backward Direction)으로 모두 처리함으로써 기존의 순환 구조를 확장한다. 이를 통해 생성된 표현은 이전 관측값과 이후 관측값의 정보를 모두 통합한다. 이러한 접근 방식은 오프라인 언어 분석(Offline Language Analysis)과 시퀀스 분류(Sequence Classification)에 특히 유용하지만, 미래 관측값을 사용할 수 없는 엄격한 인과적 실시간 추론(Causal Real-Time Inference)에는 직접적으로 적용할 수 없다.

적층 순환 신경망(Stacked Recurrent Neural Network)은 표현 용량(Representational Capacity)을 증가시키기 위해 여러 개의 순환 계층(Recurrent Layer)을 도입한다. 하위 계층(Lower Layer)은 비교적 단순한 시간적 패턴(Temporal Pattern)을 학습할 수 있으며, 상위 계층(Higher Layer)은 더욱 추상적인 관계(Abstract Relationship)와 문맥적 구조(Contextual Structure)를 포착할 수 있다. 그러나 신경망의 깊이(Network Depth)가 증가하면 계산 요구사항(Computational Requirement)과 최적화 복잡성(Optimization Complexity)도 증가하므로, 아키텍처 설계(Architecture Design)와 학습 안정성(Training Stability)이 중요한 공학적 고려사항이 된다.

자연어 처리(Natural Language Processing, NLP) 분야에서 RNN은 역사적으로 언어 모델링(Language Modeling), 감성 분석(Sentiment Analysis), 개체명 인식(Named Entity Recognition, NER), 기계 번역(Machine Translation)에 활용되어 왔다. 이전 단어의 정보를 은닉 표현(Hidden Representation)에 통합하는 능력은 개별 토큰(Token)을 넘어서는 문맥적 관계(Contextual Relationship)를 모델링할 수 있도록 한다. 오늘날 트랜스포머(Transformer)가 많은 언어 처리 응용 분야를 주도하고 있지만, RNN은 신경망 기반 시퀀스 모델링(Neural Sequence Modeling)의 발전 과정을 이해하는 데 여전히 중요하다.

시계열 모델링(Time Series Modeling)은 순환 신경망의 또 다른 주요 응용 분야이다. RNN은 과거 측정값 사이의 관계를 학습하여 예측(Forecasting), 이상 탐지(Anomaly Detection), 운영 상태 추정(Operational State Estimation)을 지원할 수 있다. 예를 들어 제조 환경(Manufacturing Environment)에서 순환 모델(Recurrent Model)은 온도(Temperature), 진동(Vibration), 전류(Electrical Current), 압력(Pressure) 측정값을 처리하여 비정상적인 장비 동작(Abnormal Equipment Behavior)과 관련된 변화 패턴(Evolving Pattern)을 식별할 수 있다.

로봇공학 및 제어 시스템(Robotics and Control System)에서 순환 신경망은 카메라(Camera), 관성 센서(Inertial Sensor), 엔코더(Encoder), 기타 측정 장치(Measurement Device)로부터 수집되는 연속적인 관측값을 통합할 수 있다. 은닉 상태는 개별 측정값만으로는 완전히 관측하기 어려운 환경 변화(Environmental Change)와 시스템 동역학(System Dynamics)에 대한 학습된 표현을 제공할 수 있다. 이러한 능력은 부분 관측 가능 환경(Partially Observable Environment)과 연속적인 인지-행동 과정(Continuous Perception-Action Process)에서 특히 중요하다.

공학적 관점(Engineering Perspective)에서 순환 추론(Recurrent Inference)은 고정 차원의 은닉 상태(Fixed-Dimensional Hidden State)를 유지하면서 새롭게 유입되는 관측값을 점진적으로 처리할 수 있다는 장점을 제공한다. 그러나 순차적 의존성(Sequential Dependency)은 시간 단계 사이의 병렬 계산(Parallel Computation)을 제한하므로 학습 처리량(Training Throughput)이 감소할 수 있다. 따라서 실제 배포(Practical Deployment)에서는 시퀀스 길이, 계산 지연시간(Computational Latency), 상태 초기화(State Initialization), 메모리 사용량(Memory Consumption), 운영 신뢰성(Operational Reliability)을 신중하게 고려해야 한다.

기존 RNN의 한계는 더욱 발전된 순환 신경망 아키텍처인 장단기 기억 신경망(Long Short-Term Memory, LSTM)과 게이트 순환 유닛(Gated Recurrent Unit, GRU)의 개발을 촉진하였다. 이러한 아키텍처는 정보 유지(Information Retention)와 상태 갱신(State Update)을 조절하는 게이팅 메커니즘(Gating Mechanism)을 도입한다. 더욱 긴 시간 간격에 걸쳐 관련 정보를 유지할 수 있는 향상된 능력은 순환 기반 시퀀스 모델링(Recurrent Sequence Modeling)의 실질적인 적용 가능성을 크게 확장한다.

RNN에 대한 이해는 현대적인 시간적 지능(Temporal Intelligence)을 학습하기 위한 필수적인 기반을 형성한다. 은닉 상태 표현(Hidden-State Representation), 순환 상태 전이(Recurrent State Transition), 시간적 의존성(Temporal Dependency), 기울기 전파(Gradient Propagation)와 같은 개념은 고급 시퀀스 아키텍처(Advanced Sequence Architecture), 상태 공간 모델(State-Space Model), 학습된 세계 모델(Learned World Model)에서도 여전히 중요하다. 따라서 순환 신경망은 인공지능 발전 과정에서 역사적으로 중요한 기술인 동시에, 시간의 흐름에 따라 동작하는 지능형 시스템(Intelligent System)을 이해하고 설계하기 위한 지속적인 개념적 기반(Conceptual Foundation)을 제공한다.

## 02.01 RNN Cell Architecture

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

순환 신경망 셀(Recurrent Neural Network Cell, RNN Cell)은 순환 아키텍처(Recurrent Architecture) 내에서 순차 정보(Sequential Information)를 처리하는 기본적인 계산 단위(Computational Unit)이다. 기존의 인공 뉴런(Artificial Neuron)이나 순전파 계층(Feedforward Layer)과 달리, RNN 셀은 현재 입력과 이전 계산 단계에서 생성된 내부 상태(Internal State)를 함께 입력받는다. 이러한 아키텍처적 특성(Architectural Characteristic)을 통해 신경망은 과거 문맥(Historical Context)을 현재의 표현(Representation)과 예측(Prediction)에 통합할 수 있다.

RNN 셀의 주요 구성 요소(Component)는 입력 벡터(Input Vector), 이전 은닉 상태(Previous Hidden State), 학습 가능한 가중치 행렬(Trainable Weight Matrix), 편향 매개변수(Bias Parameter), 비선형 활성화 함수(Nonlinear Activation Function)로 구성된다. 이러한 구성 요소들은 새로운 관측값과 축적된 과거 정보를 갱신된 은닉 상태로 변환하는 상태 전이 메커니즘(State Transition Mechanism)을 형성한다. 응용 분야에 따라 갱신된 상태는 출력 예측(Output Prediction)을 생성하는 데에도 활용될 수 있다.

입력 벡터(Input Vector)는 특정 시간 단계(Time Step)에서 신경망에 제공되는 정보를 나타낸다. 입력 벡터의 차원(Dimensionality)은 처리 대상인 순차 데이터(Sequential Data)의 특성에 따라 결정된다. 자연어 처리(Natural Language Processing, NLP)에서는 입력이 단어 임베딩(Word Embedding)으로 구성될 수 있으며, 시계열 모델링(Time Series Modeling)에서는 여러 수치적 측정값(Numerical Measurement)을 포함할 수 있다. 로봇공학(Robotics)에서는 센서 측정값(Sensor Reading), 구동기 피드백(Actuator Feedback), 환경 관측값(Environmental Observation)을 결합하여 입력 벡터를 구성할 수 있다.

은닉 상태(Hidden State)는 RNN 셀의 내부 메모리(Internal Memory) 역할을 수행한다. 일반적으로 이전 관측값에서 추출된 관련 정보를 요약하는 고정 차원의 수치 벡터(Fixed-Dimensional Numerical Vector)로 표현된다. 모든 과거 입력을 명시적으로 저장하는 대신, 은닉 상태는 압축되고 지속적으로 갱신되는 표현(Continuously Updated Representation)을 유지한다. 이러한 표현의 효과성(Effectiveness)은 신경망 아키텍처, 학습 과정(Training Process), 기저에 존재하는 시간적 관계(Temporal Relationship)의 복잡성에 따라 달라진다.

은닉 상태의 차원은 일반적으로 은닉 크기(Hidden Size)라고 한다. 더 큰 은닉 크기는 일반적으로 더 높은 표현 용량(Representational Capacity)을 제공하여 신경망이 더욱 복잡한 시간적 패턴(Temporal Pattern)을 인코딩할 수 있도록 한다. 그러나 은닉 크기를 증가시키면 학습 가능한 매개변수(Trainable Parameter)의 수와 계산 요구사항(Computational Requirement)이 증가하고, 과적합(Overfitting)의 잠재적 위험도 커진다. 따라서 적절한 은닉 크기를 선택하는 것은 중요한 아키텍처 설계 결정(Architectural Design Decision)이다.

입력-은닉 가중치 행렬(Input-to-Hidden Weight Matrix)은 현재 입력이 갱신된 은닉 상태에 어떻게 기여하는지를 결정한다. 이 행렬은 입력 벡터를 은닉 표현 공간(Hidden Representation Space)으로 투영하는 학습된 선형 변환(Learned Linear Transformation)을 수행한다. 학습 과정에서 행렬의 매개변수는 학습 목적(Learning Objective)과 관련된 입력 특성(Input Characteristic)을 식별하도록 조정되며, 이를 통해 신경망은 개별 순차 관측값(Sequential Observation)에서 의미 있는 특징(Meaningful Feature)을 추출할 수 있다.

은닉-은닉 가중치 행렬(Hidden-to-Hidden Weight Matrix)은 이전 은닉 상태에 적용되는 순환 변환(Recurrent Transformation)을 정의한다. 이 행렬은 과거 정보(Historical Information)가 이후 계산 단계에 어떤 영향을 미치는지를 결정하기 때문에 특히 중요하다. 순환 변환의 반복적인 적용을 통해 시퀀스 내부의 시간적 관계가 형성된다. 또한 행렬의 수치적 특성(Numerical Property)은 정보 유지(Information Retention), 기울기 전파(Gradient Propagation), 학습 안정성(Training Stability)에 상당한 영향을 미친다.

편향 매개변수(Bias Parameter)는 은닉 상태 변환(Hidden-State Transformation)에 추가적인 유연성(Flexibility)을 제공한다. 활성화 함수가 적용되기 전에 학습 가능한 오프셋(Trainable Offset)을 도입함으로써, 편향은 신경망이 현재 입력과 이전 은닉 상태에 독립적으로 자신의 반응(Response)을 조정할 수 있도록 한다. 편향은 일반적으로 전체 매개변수 수(Parameter Count)에서 비교적 작은 비중을 차지하지만, 순환 계산 단위(Recurrent Computational Unit)의 표현 능력(Expressive Capacity)과 적응성(Adaptability)을 향상시키는 데 기여한다.

활성화 함수(Activation Function)는 RNN 셀에 비선형성(Nonlinearity)을 도입하여 선형 변환(Linear Transformation)만으로는 표현할 수 없는 관계를 모델링할 수 있도록 한다. 쌍곡 탄젠트 함수(Hyperbolic Tangent Function, Tanh)는 수치적 값을 -1과 +1 사이의 제한된 구간(Bounded Interval)으로 매핑하기 때문에 기존 RNN 셀에서 일반적으로 사용된다. 아키텍처 요구사항(Architectural Requirement)에 따라 정류 선형 유닛(Rectified Linear Unit, ReLU)을 포함한 다른 활성화 함수도 사용할 수 있다.

은닉 상태 갱신(Hidden-State Update)은 변환된 현재 입력(Transformed Current Input), 변환된 이전 은닉 상태(Transformed Previous Hidden State), 편향 매개변수를 결합함으로써 수행된다. 결합된 결과는 이후 활성화 함수를 통과하여 갱신된 은닉 상태(Updated Hidden State)를 생성한다. 이러한 연산(Operation)은 모든 시간 단계에서 반복되며, 신경망이 일관된 계산 구조(Computational Structure)를 유지하면서 새로운 관측값과 이전까지 축적된 정보를 점진적으로 통합할 수 있도록 한다.

RNN 셀의 은닉 상태와 출력(Output) 사이에는 중요한 아키텍처적 차이(Architectural Distinction)가 존재한다. 은닉 상태는 이후 시간 단계로 전달되는 내부 정보를 나타내는 반면, 출력은 후속 구성 요소(Downstream Component)에 제공되는 정보를 나타낸다. 일부 구현(Implementation)에서는 은닉 상태 자체가 셀의 출력으로 반환된다. 다른 구성(Configuration)에서는 추가적인 은닉-출력 변환(Hidden-to-Output Transformation)을 통해 특정 작업에 적합한 예측값(Task-Specific Prediction)을 생성한다.

출력 변환(Output Transformation)은 일반적으로 은닉 상태를 필요한 출력 공간(Output Space)으로 투영하는 학습 가능한 가중치 행렬과 선택적인 편향 벡터(Bias Vector)로 구성된다. 분류 작업(Classification Task)에서는 생성된 값을 소프트맥스 함수(Softmax Function) 또는 시그모이드 함수(Sigmoid Function)를 사용하여 클래스 확률(Class Probability)로 변환할 수 있다. 회귀(Regression) 및 예측(Forecasting) 작업에서는 선형 출력 변환(Linear Output Transformation)을 통해 출력 범위에 불필요한 제약을 가하지 않고 연속적인 수치 예측값(Continuous Numerical Prediction)을 생성할 수 있다.

매개변수 공유(Parameter Sharing)는 RNN 셀을 정의하는 핵심적인 아키텍처 특성 중 하나이다. 동일한 입력-은닉 가중치 행렬과 은닉-은닉 가중치 행렬이 모든 시간 단계에 걸쳐 재사용된다. 따라서 학습 가능한 매개변수의 수는 시퀀스 길이(Sequence Length)에 따라 직접적으로 증가하지 않는다. 이러한 설계는 순환 신경망이 가변 길이 시퀀스(Variable-Length Sequence)를 처리하면서 시간 차원(Temporal Dimension) 전체에 적용할 수 있는 일관된 변환 규칙(Transformation Rule)을 학습하도록 한다.

초기 은닉 상태(Initial Hidden State)는 순환 계산(Recurrent Computation)의 시작 조건(Starting Condition)을 설정한다. 일반적으로 모든 원소가 0인 벡터(Zero Vector)로 초기화되지만, 학습 가능한 초기 상태(Learned Initial State)나 외부 정보에서 생성된 상태도 사용할 수 있다. 연속 스트리밍 응용 분야(Continuous Streaming Application)에서는 하나의 처리 구간(Processing Segment)에서 생성된 최종 은닉 상태가 다음 구간의 초기 상태로 사용될 수 있다. 적절한 초기화(Initialization) 및 상태 초기화 정책(Reset Policy)은 의미 있는 시간적 문맥(Temporal Context)을 유지하는 데 필수적이다.

RNN 셀의 아키텍처는 시간적 펼침(Temporal Unrolling)이라는 개념을 통해 더욱 명확하게 이해할 수 있다. 순환 신경망이 시퀀스를 처리할 때 동일한 계산 단위가 연속적인 시간 단계에 걸쳐 개념적으로 복제된다. 각각의 개념적 인스턴스(Conceptual Instance)는 서로 다른 입력과 이전 인스턴스에서 생성된 은닉 상태를 전달받는다. 이러한 외형상의 복제(Apparent Replication)에도 불구하고 모든 인스턴스는 동일한 기반 학습 매개변수(Underlying Trainable Parameter)를 공유한다.

구현 관점(Implementation Perspective)에서 RNN 셀은 단일 순환 상태 전이(Single Recurrent State Transition)를 수행하는 반면, RNN 계층(RNN Layer)은 전체 시퀀스에 걸쳐 반복적인 셀 실행(Cell Execution)을 관리한다. 이러한 구분은 딥러닝 프레임워크(Deep Learning Framework)에서 중요하다. 셀 수준 인터페이스(Cell-Level Interface)는 개별 시간 단계에 대한 명시적 제어(Explicit Control)를 제공하는 반면, 계층 수준 인터페이스(Layer-Level Interface)는 시퀀스 처리(Sequence Processing), 배치 처리(Batching), 상태 관리(State Management), 다른 신경망 구성 요소와의 통합(Integration)을 단순화한다.

여러 시퀀스를 동시에 처리하는 경우, 입력과 은닉 상태는 배치 텐서(Batched Tensor)로 표현된다. 일반적인 순환 입력 텐서(Recurrent Input Tensor)는 배치 크기(Batch Size), 시퀀스 길이(Sequence Length), 입력 특징 크기(Input Feature Size)에 대응하는 차원으로 구성된다. 은닉 상태 텐서(Hidden-State Tensor)는 배치 내 각 시퀀스에 대한 은닉 표현(Hidden Representation)을 포함한다. 올바른 텐서 차원 관리(Tensor Dimension Management)는 순환 상태(Recurrent State)가 각각의 대응하는 입력 시퀀스와 올바르게 연결된 상태를 유지하도록 보장하는 데 필수적이다.

가변 길이 시퀀스 처리(Variable-Length Sequence Processing)는 추가적인 아키텍처 및 구현상의 고려사항을 발생시킨다. 패딩(Padding)은 서로 다른 길이의 시퀀스를 포함하는 배치를 구성하기 위해 일반적으로 사용되며, 마스킹(Masking) 또는 압축 시퀀스 메커니즘(Packed-Sequence Mechanism)은 인위적으로 추가된 패딩 위치가 순환 계산에 잘못된 영향을 미치는 것을 방지한다. 적절한 처리 과정이 없다면 패딩된 관측값(Padded Observation)이 은닉 상태 표현을 변경하고, 학습 및 추론(Training and Inference) 과정에서 의도하지 않은 오류를 발생시킬 수 있다.

순환 연결(Recurrent Connection)은 정보와 기울기가 아키텍처 내부에서 어떻게 전파되는지도 결정한다. 은닉-은닉 변환이 반복적으로 적용되기 때문에 해당 변환의 특성은 과거 정보가 보존(Preservation), 감쇠(Attenuation), 증폭(Amplification)되는 방식에 영향을 미친다. 기존 RNN 셀에는 정보 유지를 명시적으로 제어하는 메커니즘(Explicit Control Mechanism)이 부족하므로, 기울기 소실(Vanishing Gradient), 기울기 폭발(Exploding Gradient), 장기 의존성 학습(Long-Term Dependency Learning)의 어려움에 취약하다.

게이트 기반 순환 아키텍처(Gated Recurrent Architecture)와 비교하면 기존 RNN 셀은 비교적 단순한 계산 구조를 유지한다. 장단기 기억 신경망(Long Short-Term Memory, LSTM) 셀은 별도의 셀 상태(Cell State)와 여러 게이팅 메커니즘(Gating Mechanism)을 도입하는 반면, 게이트 순환 유닛(Gated Recurrent Unit, GRU)은 초기화 게이트(Reset Gate)와 갱신 게이트(Update Gate)를 통해 상태 갱신을 조절한다. 이러한 확장 구조(Extended Architecture)는 시간적 정보 흐름(Temporal Information Flow)에 대한 제어 능력을 향상시키지만, 추가적인 매개변수와 계산 연산(Computational Operation)을 필요로 한다.

실제 응용 분야(Practical Application)에서 RNN 셀은 순차 관측값을 문맥 인식 표현(Context-Aware Representation)으로 변환하기 위한 재사용 가능한 메커니즘(Reusable Mechanism)을 제공한다. 언어 처리 시스템(Language Processing System)은 은닉 상태를 활용하여 이전 토큰(Preceding Token)을 표현할 수 있으며, 산업 모니터링 시스템(Industrial Monitoring System)은 변화하는 장비 상태(Equipment Condition)를 인코딩할 수 있다. 또한 로봇 시스템(Robotic System)은 연속적인 센서 측정값을 통합할 수 있다. 이러한 응용 분야들은 시간에 따라 변화하는 내부 상태를 유지한다는 공통적인 아키텍처 원리(Architectural Principle)를 공유한다.

RNN 셀은 추론 과정(Inference Process)을 점진적으로 수행할 수 있기 때문에 실시간 및 엣지 컴퓨팅 환경(Real-Time and Edge Computing Environment)에서도 중요하다. 은닉 상태가 설정되면 신경망은 전체 과거 시퀀스(Historical Sequence)를 다시 계산하지 않고 새로운 관측값을 처리할 수 있다. 이러한 특성은 과거 데이터 저장 요구사항(Historical Data Storage Requirement)을 줄이고 연속 추론(Continuous Inference)을 지원할 수 있다. 다만 순차 실행(Sequential Execution)은 상호 의존적인 시간 단계 사이의 병렬화(Parallelization)를 제한한다.

RNN 셀 아키텍처에 대한 이해는 수학적 정식화(Mathematical Formulation), 시간 역전파(Backpropagation Through Time, BPTT), 기본 순환 신경망 구현(Vanilla RNN Implementation), 순환 신경망 최적화 전략(Recurrent Optimization Strategy)을 학습하기 위한 기반을 형성한다. 또한 양방향 순환 신경망(Bidirectional Recurrent Neural Network), 적층 순환 신경망(Stacked Recurrent Neural Network), 게이트 순환 유닛(Gated Recurrent Unit), 고급 시간적 모델(Advanced Temporal Model)을 이해하기 위한 아키텍처적 기반을 제공한다. 핵심 원리는 현재 관측값과 과거 표현을 지속적으로 변환하여 시간에 따라 변화하는 내부 상태(Evolving Internal State)를 형성하는 것이다.

## 02.02 Mathematical Formulation

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

순환 신경망(Recurrent Neural Network, RNN)의 수학적 정식화(Mathematical Formulation)는 순차 정보(Sequential Information)가 내부 표현(Internal Representation)과 출력 예측(Output Prediction)으로 변환되는 방식을 형식적으로 설명한다. 순전파 신경망(Feedforward Neural Network)과 달리, 순환 신경망은 연속적인 계산 단계(Computational Step) 사이에 수학적 의존성(Mathematical Dependency)을 도입한다. 이러한 의존성을 통해 신경망의 현재 상태는 새롭게 관측된 정보와 이전까지 축적된 문맥(Context)을 모두 반영할 수 있다.

순차 입력(Sequential Input)은 순서가 있는 벡터의 집합 X = (x₁, x₂, \..., xₜ, \..., x_T)로 수학적으로 표현할 수 있으며, 여기서 T는 전체 시퀀스 길이(Sequence Length)를 나타내고 xₜ는 시간 단계(Time Step) t에서의 입력 벡터(Input Vector)를 나타낸다. 각각의 입력 벡터는 차원이 dₓ인 수치적 특징 공간(Numerical Feature Space)에 속한다. 이러한 벡터의 순서(Ordering)는 매우 중요하다. 벡터의 위치가 변경되면 시간적 관계(Temporal Relationship)가 달라질 수 있으며, 결과적으로 신경망에서 생성되는 예측값도 달라질 수 있기 때문이다.

RNN의 내부 표현(Internal Representation)은 은닉 상태(Hidden State)의 시퀀스 H = (h₁, h₂, \..., hₜ, \..., h_T)로 정의되며, 여기서 hₜ는 시간 단계 t에서의 은닉 상태를 나타낸다. 각각의 은닉 상태는 일반적으로 은닉 크기(Hidden Size)라고 하는 차원 dₕ의 수치 공간(Numerical Space)에 속한다. 은닉 상태는 과거 관측값(Historical Observation)의 압축된 표현(Compressed Representation)으로 기능하며, 연속적인 순환 계산(Recurrent Computation) 사이의 수학적 연결(Mathematical Connection)을 제공한다.

기존 RNN의 기본적인 상태 전이 방정식(State Transition Equation)은 hₜ = φ(Wₓₕxₜ + Wₕₕhₜ₋₁ + bₕ)로 표현되며, 여기서 φ는 비선형 활성화 함수(Nonlinear Activation Function)를 나타낸다. 행렬 Wₓₕ는 현재 입력을 변환하고, Wₕₕ는 이전 은닉 상태를 변환한다. 벡터 bₕ는 은닉 상태 편향(Hidden-State Bias)을 나타낸다. 이러한 방정식은 외부 관측값(External Observation)과 과거 표현(Historical Representation)이 갱신된 내부 상태(Updated Internal State)를 공동으로 결정하는 방식을 정의한다.

순환 방정식(Recurrent Equation)의 차원 일관성(Dimensional Consistency)은 수학적 유효성(Mathematical Validity)을 확보하는 데 필수적이다. 입력-은닉 행렬(Input-to-Hidden Matrix) Wₓₕ의 차원은 dₕ × dₓ이며, 은닉-은닉 행렬(Hidden-to-Hidden Matrix) Wₕₕ의 차원은 dₕ × dₕ이다. 편향 벡터(Bias Vector) bₕ의 차원은 dₕ이다. 따라서 두 행렬-벡터 곱셈(Matrix-Vector Multiplication)은 동일한 차원의 벡터를 생성하며, 활성화 함수를 적용하기 전에 원소별 덧셈(Element-Wise Addition)을 통해 결과를 결합할 수 있다.

비선형 활성화 함수(Nonlinear Activation Function)는 결합된 선형 변환(Linear Transformation)이 다음 은닉 상태로 변환되는 방식을 결정한다. 일반적으로 사용되는 활성화 함수는 쌍곡 탄젠트 함수(Hyperbolic Tangent Function, Tanh)이며, 수학적으로 tanh(z) = (exp(z) − exp(−z)) / (exp(z) + exp(−z))로 정의된다. 출력값은 -1과 +1 사이로 제한되므로 은닉 상태의 값(Hidden-State Value)을 일정한 범위로 제어하면서 신경망이 비선형 시간적 관계(Nonlinear Temporal Relationship)를 표현할 수 있도록 한다.

초기 은닉 상태(Initial Hidden State) h₀는 순환 과정(Recurrent Process)의 시작 조건(Starting Condition)을 정의한다. 일반적으로 h₀ = 0으로 표현되는 영벡터(Zero Vector)로 초기화된다. 또는 h₀를 학습 가능한 매개변수(Trainable Parameter)로 표현하거나 외부 문맥 정보(External Contextual Information)에서 생성할 수도 있다. 초기 상태의 선택은 초기 순환 계산에 영향을 미치며, 신경망이 비어 있는 표현(Empty Representation)으로 처리를 시작할지 또는 이전에 형성된 문맥적 지식(Contextual Knowledge)을 활용하여 처리를 시작할지를 결정한다.

은닉 상태 방정식(Hidden-State Equation)의 재귀적 특성(Recursive Nature)은 연속적인 시간 단계를 살펴보면 명확하게 나타난다. 첫 번째 은닉 상태는 h₁ = φ(Wₓₕx₁ + Wₕₕh₀ + bₕ)로 계산되며, 두 번째 은닉 상태는 h₂ = φ(Wₓₕx₂ + Wₕₕh₁ + bₕ)로 계산된다. 첫 번째 방정식을 두 번째 방정식에 대입하면 두 번째 은닉 상태가 첫 번째 입력에도 간접적으로 의존한다는 사실을 확인할 수 있다. 이를 통해 시간적 정보 전파(Temporal Information Propagation)를 위한 수학적 메커니즘(Mathematical Mechanism)이 형성된다.

RNN의 출력(Output)은 추가적인 변환 zₜ = Wₕᵧhₜ + bᵧ와 선택적인 출력 활성화 함수(Output Activation Function) yₜ = ψ(zₜ)를 통해 수학적으로 정의할 수 있다. 은닉-출력 행렬(Hidden-to-Output Matrix) Wₕᵧ는 은닉 표현(Hidden Representation)을 차원이 dᵧ인 출력 공간(Output Space)으로 매핑한다. 출력 활성화 함수 ψ의 선택은 분류(Classification), 회귀(Regression), 확률적 시퀀스 예측(Probabilistic Sequence Prediction)과 같은 학습 목적(Learning Objective)에 따라 달라진다.

다중 클래스 분류(Multiclass Classification)에서는 일반적으로 출력 로짓(Output Logit)에 소프트맥스 함수(Softmax Function)를 적용한다. 클래스 i에 할당되는 확률은 pᵢ = exp(zᵢ) / Σⱼ exp(zⱼ)로 계산되며, 분모는 모든 출력 클래스에 대한 지수 함수값(Exponential Value)의 합을 나타낸다. 이러한 변환은 모든 원소의 합이 1인 정규화된 확률 분포(Normalized Probability Distribution)를 생성한다. 반면 회귀 작업(Regression Task)에서는 연속적인 수치 예측값(Continuous Numerical Prediction)을 유지하기 위해 항등 함수(Identity Function)를 출력 활성화 함수로 사용할 수 있다.

시간에 걸친 매개변수 공유(Parameter Sharing Across Time)는 순환 신경망을 정의하는 핵심적인 수학적 특성(Mathematical Property)이다. 행렬 Wₓₕ, Wₕₕ, Wₕᵧ와 관련 편향(Bias)은 모든 시간 단계에서 동일하게 유지된다. 각 변환에 하나의 편향 벡터를 사용하는 기존 RNN의 전체 매개변수 수(Total Parameter Count)는 dₕdₓ + dₕ² + dₕ + dᵧdₕ + dᵧ로 표현된다. 이러한 매개변수 수는 입력 시퀀스에 포함된 관측값의 개수가 아니라 아키텍처 차원(Architectural Dimension)에 의해 결정된다.

순환 정식화(Recurrent Formulation)는 현재 입력과 이전 은닉 상태를 연결한 표현(Concatenated Representation)을 사용하여 나타낼 수도 있다. 결합 벡터(Combined Vector)를 uₜ = [xₜ; hₜ₋₁]로 정의하고, 결합 가중치 행렬(Combined Weight Matrix)을 W = [Wₓₕ Wₕₕ]로 정의하면 상태 전이는 hₜ = φ(Wuₜ + bₕ)로 표현된다. 이러한 수학적으로 동등한 표현(Equivalent Mathematical Representation)은 두 개의 개별 선형 변환을 하나의 행렬 곱셈(Matrix Multiplication)으로 결합함으로써 구현(Implementation)을 단순화할 수 있다.

RNN의 학습 목적(Learning Objective)은 예측 출력(Predicted Output)과 목표값(Target Value) 사이의 차이를 측정하는 손실 함수(Loss Function)를 통해 정의된다. 시간 단계가 정렬된 시퀀스-시퀀스 지도 학습(Sequence-to-Sequence Supervision)에서 전체 손실(Total Loss)은 L = Σₜ ℓ(yₜ, qₜ)로 표현할 수 있다. 여기서 qₜ는 시간 단계 t에서의 목표값을 나타내며, ℓ은 개별 손실 함수(Individual Loss Function)를 나타낸다. 또는 누적 손실(Accumulated Loss)의 크기를 정규화하기 위해 유효한 시간 단계(Valid Time Step)에 걸쳐 평균을 계산할 수도 있다.

다대일 구성(Many-to-One Configuration)에서는 일반적으로 마지막 유효 은닉 상태(Final Valid Hidden State) h_T에서 생성된 출력을 사용하여 손실 함수를 평가한다. 다대다 구성(Many-to-Many Configuration)에서는 여러 출력 위치(Output Position)에 걸쳐 손실을 계산할 수 있다. 이러한 수학적 변형(Mathematical Variation)을 통해 동일한 순환 상태 전이 메커니즘(Recurrent State Transition Mechanism)은 내부 순환 아키텍처(Internal Recurrent Architecture)나 매개변수 공유 특성을 근본적으로 변경하지 않고도 다양한 지도 학습 구조(Supervision Structure)를 지원할 수 있다.

순환 매개변수(Recurrent Parameter)의 최적화(Optimization)를 위해서는 각각의 학습 가능한 가중치와 편향에 대해 손실이 어떻게 변화하는지를 계산해야 한다. 동일한 매개변수가 여러 시간 단계에 참여하기 때문에 해당 매개변수의 기울기(Gradient)는 직접적인 영향(Immediate Effect)뿐만 아니라 이후 은닉 상태를 통해 전달되는 간접적인 영향(Indirect Influence)도 고려해야 한다. 시간 역전파(Backpropagation Through Time, BPTT)는 이러한 누적 기울기 기여분(Accumulated Gradient Contribution)을 계산하기 위한 수학적 프레임워크(Mathematical Framework)를 제공한다.

이전 은닉 상태에 대한 현재 은닉 상태의 미분(Derivative)은 야코비안 행렬(Jacobian Matrix)로 표현된다. aₜ = Wₓₕxₜ + Wₕₕhₜ₋₁ + bₕ라고 정의하면, 국소 순환 야코비안(Local Recurrent Jacobian)은 Jₜ = diag(φ′(aₜ))Wₕₕ로 표현된다. 이러한 수식은 비선형 활성화 함수의 도함수(Derivative)와 순환 가중치 행렬(Recurrent Weight Matrix)을 결합하며, 이전 상태의 미세한 변화(Small Change)가 갱신된 상태에 어떤 영향을 미치는지를 설명한다.

이전 은닉 상태 hₖ가 이후 은닉 상태 hₜ에 미치는 영향은 연쇄 법칙(Chain Rule)을 반복적으로 적용하여 결정된다. t가 k보다 큰 경우 해당 미분은 ∂hₜ/∂hₖ = JₜJₜ₋₁ \... Jₖ₊₁로 표현된다. 이러한 야코비안 행렬의 곱(Product of Jacobian Matrices)은 시간적 기여도 할당(Temporal Credit Assignment)을 이해하는 데 핵심적이다. 시간적으로 멀리 떨어진 계산 단계에 관한 정보가 매개변수 최적화(Parameter Optimization)에 어떻게 기여하는지를 결정하기 때문이다.

순환 야코비안(Recurrent Jacobian)의 반복적인 곱셈은 기울기의 크기(Gradient Magnitude)를 상당히 감소시키거나 증가시킬 수 있다. 관련 변환이 기울기 벡터(Gradient Vector)를 지속적으로 축소하면 결과적으로 학습 신호(Learning Signal)가 극도로 작아질 수 있으며, 이는 기울기 소실 문제(Vanishing Gradient Problem)를 발생시킨다. 반대로 반복적인 증폭(Repeated Amplification)은 기울기 폭발 문제(Exploding Gradient Problem)를 발생시킬 수 있다. 이러한 수학적 특성은 기존 RNN이 장기 의존성(Long-Term Dependency)을 학습하는 데 어려움을 겪는 이유를 설명한다.

쌍곡 탄젠트 활성화 함수(Hyperbolic Tangent Activation Function)의 도함수는 tanh′(z) = 1 − tanh²(z)로 표현된다. 입력의 크기(Input Magnitude)가 커지면 활성화 함수는 포화 영역(Saturation Region)에 접근하고, 도함수는 0에 가까워진다. 결과적으로 포화된 순환 유닛(Saturated Recurrent Unit)을 반복적으로 통과하는 전파 과정은 기울기 신호(Gradient Signal)를 상당히 약화시킬 수 있다. 적절한 가중치 초기화(Weight Initialization)와 활성화 값의 크기 제어(Controlled Activation Magnitude)는 학습 과정에서 기울기 전파(Gradient Propagation)를 개선하는 데 도움을 줄 수 있다.

순환 가중치 행렬의 수학적 특성은 은닉 상태 동역학(Hidden-State Dynamics)에도 영향을 미친다. 외부 입력이 없고 편향이 0이라고 가정한 단순화된 선형 RNN(Linear RNN)에서는 순환 관계가 hₜ = Wₕₕhₜ₋₁로 표현된다. 이를 반복적으로 대입하면 hₜ = Wₕₕᵗh₀가 된다. 순환 행렬(Recurrent Matrix)의 고윳값(Eigenvalue)과 스펙트럼 반지름(Spectral Radius)은 점근적 상태 거동(Asymptotic State Behavior)의 특성을 파악하는 데 도움을 준다. 다만 실제 신경망에서는 비선형 활성화(Nonlinear Activation)와 과도 증폭(Transient Amplification)에 대한 추가적인 고려가 필요하다.

배치 처리(Batch Processing)는 개별 벡터에 대한 수학적 정식화를 여러 독립적인 시퀀스를 포함하는 행렬로 확장한다. 행 중심 표현 방식(Row-Oriented Convention)을 사용하면 입력 배치(Input Batch) Xₜ와 은닉 상태 배치(Hidden-State Batch) Hₜ₋₁를 Hₜ = φ(XₜWₓₕᵀ + Hₜ₋₁Wₕₕᵀ + bₕ)로 처리할 수 있다. 편향은 배치 원소(Batch Element) 전체에 걸쳐 브로드캐스팅(Broadcasting)되며, 이를 통해 시간 차원(Temporal Dimension)의 순환 의존성을 유지하면서 독립적인 시퀀스 사이의 효율적인 병렬 계산(Parallel Computation)을 수행할 수 있다.

기존 RNN의 계산 복잡도(Computational Complexity)는 시퀀스 길이, 입력 차원(Input Dimensionality), 은닉 크기, 출력 차원(Output Dimensionality)에 따라 결정된다. 단일 시퀀스(Single Sequence)에 대한 은닉 상태 변환에는 대략 O(T(dₕdₓ + dₕ²))의 연산이 필요하다. 모든 시간 단계에서 출력이 생성되는 경우 추가적으로 O(Tdᵧdₕ)의 계산 비용(Computational Cost)이 발생한다. 매개변수가 공유되더라도 순환 의존성(Recurrent Dependency)으로 인해 연속적인 상태 전이는 시간적 순서(Temporal Order)에 따라 계산되어야 한다.

RNN의 수학적 정식화는 순환 계산(Recurrent Computation), 시간적 표현 학습(Temporal Representation Learning), 시퀀스 최적화(Sequence Optimization)를 이해하기 위한 통합적인 기반(Unified Foundation)을 형성한다. 재귀 방정식(Recursive Equation)은 현재 관측값과 과거 상태를 연결하며, 기울기 방정식(Gradient Equation)은 장기 정보 전파(Long-Term Information Propagation)와 관련된 어려움을 보여준다. 이러한 원리는 시간 역전파(Backpropagation Through Time), 기본 순환 신경망 구현(Vanilla RNN Implementation), 게이트 기반 순환 아키텍처(Gated Recurrent Architecture), 고급 시간적 모델링 기법(Advanced Temporal Modeling Technique)을 학습하기 위한 필수적인 수학적 배경(Mathematical Background)을 제공한다.

## 02.03 Backpropagation Through Time [w/Code]

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

시간 역전파(Backpropagation Through Time, BPTT)는 연속적인 시간 단계(Time Step)에 걸쳐 기울기(Gradient)를 계산함으로써 순환 신경망(Recurrent Neural Network, RNN)을 학습시키는 기본적인 학습 알고리즘(Learning Algorithm)이다. 순전파 신경망(Feedforward Neural Network)의 계층을 따라 오차를 전파하는 기존 역전파(Backpropagation)와 달리, BPTT는 기울기 계산(Gradient Computation)을 시간 차원(Temporal Dimension)으로 확장한다. 이를 통해 순환 신경망은 여러 계산 단계(Computational Step)에 걸쳐 떨어져 있는 관측값 사이의 관계를 학습할 수 있다.

BPTT의 필요성은 순환 신경망의 재귀적 아키텍처(Recursive Architecture)에서 비롯된다. 각 시간 단계에서 은닉 상태(Hidden State)는 현재 입력(Current Input)과 이전 은닉 상태(Previous Hidden State)에 모두 의존한다. 따라서 특정 시간 단계에서 발생하는 예측 오차(Prediction Error)는 시퀀스의 훨씬 이전에 수행된 계산에서 비롯될 수 있다. BPTT는 이러한 간접적인 기여도(Indirect Contribution)를 식별하고 관련 학습 가능한 매개변수(Trainable Parameter)를 조정하기 위한 체계적인 메커니즘(Systematic Mechanism)을 제공한다.

BPTT의 기본 개념은 시간적 펼침(Temporal Unrolling)이다. 순환 신경망은 개념적으로 각각 특정 시간 단계에 대응하는 일련의 계산 단위(Computational Unit)로 펼쳐질 수 있다. 이러한 계산 단위들은 펼쳐진 계산 구조(Unfolded Computational Structure) 내에서 별도의 구성 요소처럼 나타나지만, 동일한 학습 가능한 매개변수를 공유한다. 이러한 표현 방식은 순환 계산(Recurrent Computation)을 기울기가 전파될 수 있는 방향성 계산 그래프(Directed Computational Graph)로 변환한다.

순전파 단계(Forward Propagation Stage)에서 신경망은 입력 관측값(Input Observation)을 시간적 순서(Chronological Order)에 따라 처리한다. 시간 단계 t에서의 은닉 상태는 hₜ = φ(Wₓₕxₜ + Wₕₕhₜ₋₁ + bₕ)로 계산되며, 입력과 이전 은닉 상태는 공유 가중치 행렬(Shared Weight Matrix)을 사용하여 변환된다. 새롭게 생성된 각각의 은닉 상태는 다음 순환 계산의 입력으로 사용되며, 이를 통해 전체 시퀀스에 걸쳐 의존성(Dependency)이 형성된다.

지도 학습이 적용되는 각 시간 단계(Supervised Time Step)의 출력 예측값(Output Prediction)은 적절한 손실 함수(Loss Function)를 사용하여 대응하는 목표값(Target Value)과 비교된다. T개의 지도 학습 위치(Supervised Position)를 포함하는 시퀀스에서 누적 손실(Accumulated Loss)은 L = Σₜ ℓ(yₜ, qₜ)로 표현할 수 있으며, 여기서 yₜ는 예측값(Prediction)을 나타내고 qₜ는 목표값(Target)을 나타낸다. 응용 분야에 따라 손실은 모든 시간 단계에서 계산되거나 선택된 출력 위치(Output Position)에서만 계산될 수 있다.

순전파(Forward Propagation)가 완료되면 BPTT는 지도 학습이 적용되는 출력 위치에서 역전파(Backward Propagation)를 시작한다. 기울기 정보(Gradient Information)는 역시간 순서(Reverse Temporal Order)에 따라 출력 변환(Output Transformation)과 순환 은닉 상태(Recurrent Hidden State)를 통과하여 전달된다. 각각의 은닉 상태는 자신과 관련된 예측 오차와 이후 순환 계산으로부터 기울기 기여분(Gradient Contribution)을 전달받는다. 이러한 기여분은 이전 상태가 전체 학습 목적(Learning Objective)에 어떤 영향을 미치는지를 결정하기 위해 결합된다.

BPTT의 수학적 기반(Mathematical Foundation)은 미분의 연쇄 법칙(Chain Rule of Differentiation)이다. 하나의 은닉 상태는 여러 미래 예측값에 간접적으로 영향을 미치기 때문에 해당 은닉 상태의 기울기는 현재 시간 단계의 손실만으로 결정될 수 없다. 대신 전체 기울기(Total Gradient)는 해당 은닉 상태와 이후 손실을 연결하는 모든 관련 계산 경로(Computational Path)를 고려해야 한다. 이러한 과정은 순환 신경망에서 일반적으로 시간적 기여도 할당(Temporal Credit Assignment)이라고 한다.

은닉 상태 기울기(Hidden-State Gradient)는 활성화 이전 벡터(Preactivation Vector) aₜ = Wₓₕxₜ + Wₕₕhₜ₋₁ + bₕ를 사용하여 재귀적으로 표현할 수 있다. δₜ가 aₜ에 대한 전체 손실의 미분(Derivative)을 나타낸다면, δₜ = (gₜ + Wₕₕᵀδₜ₊₁) ⊙ φ′(aₜ)로 표현된다. 여기서 gₜ는 hₜ에 대한 직접적인 손실 기울기(Direct Loss Gradient)를 나타낸다. 원소별 곱셈(Element-Wise Multiplication)은 활성화 함수의 도함수(Activation Function Derivative)를 역방향 계산(Backward Computation)에 통합한다.

재귀적 기울기 방정식(Recursive Gradient Equation)은 특정 시간 단계의 오차 신호(Error Signal)가 두 가지 주요 기여분으로 구성된다는 사실을 보여준다. 첫 번째 기여분은 해당 시간 단계와 직접적으로 관련된 예측에서 발생하며, 두 번째 기여분은 이후 순환 계산으로부터 역방향으로 전달된다. 마지막 시간 단계(Final Time Step)에서는 미래 기여분(Future Contribution)이 0으로 초기화되며, 이를 통해 역전파 과정을 시작하는 데 필요한 경계 조건(Boundary Condition)이 설정된다.

순환 매개변수(Recurrent Parameter)는 시간에 걸쳐 공유되기 때문에 해당 매개변수의 기울기는 모든 계산 단계에 걸쳐 누적되어야 한다. 순환 가중치 행렬(Recurrent Weight Matrix)의 기울기는 ∂L/∂Wₕₕ = Σₜ δₜhₜ₋₁ᵀ로 표현할 수 있다. 마찬가지로 입력-은닉 가중치 기울기(Input-to-Hidden Weight Gradient)는 ∂L/∂Wₓₕ = Σₜ δₜxₜᵀ로 계산된다. 이러한 수식은 펼쳐진 순환 신경망(Unfolded Recurrent Neural Network) 전체에서 동일한 매개변수가 반복적으로 계산에 참여한다는 특성을 반영한다.

은닉 상태 편향 기울기(Hidden-State Bias Gradient)는 시퀀스 전체에 걸쳐 활성화 이전 기울기(Preactivation Gradient)를 합산하여 얻을 수 있으며, ∂L/∂bₕ = Σₜ δₜ로 표현된다. 출력 계층 기울기(Output-Layer Gradient)는 기존 역전파 원리(Conventional Backpropagation Principle)를 사용하여 지도 학습이 적용되는 출력 위치 전체에 걸쳐 누적된다. 필요한 모든 기울기가 계산되면 최적화 알고리즘(Optimization Algorithm)은 선택된 학습률(Learning Rate)과 최적화 전략(Optimization Strategy)에 따라 공유 매개변수(Shared Parameter)를 갱신한다.

BPTT와 관련된 가장 중요한 수학적 문제(Mathematical Challenge) 중 하나는 순환 야코비안 행렬(Recurrent Jacobian Matrix)의 반복적인 곱셈에서 발생한다. 이전 은닉 상태에 대한 이후 은닉 상태의 미분은 국소 상태 전이 도함수(Local State-Transition Derivative)의 곱으로 구성된다. 시간적 거리(Temporal Distance)가 증가함에 따라 이러한 행렬의 곱은 순환 계산 그래프(Recurrent Computational Graph)를 통해 전달되는 기울기의 크기(Gradient Magnitude)를 상당히 감소시키거나 증폭시킬 수 있다.

기울기 소실 문제(Vanishing Gradient Problem)는 반복적인 변환(Repeated Transformation)이 역방향으로 전파되는 기울기의 크기를 점진적으로 감소시킬 때 발생한다. 이러한 조건에서는 시간적으로 멀리 떨어진 단계에서 발생한 학습 신호(Learning Signal)가 극도로 작아진다. 결과적으로 신경망은 단기 관계(Short-Term Relationship)를 성공적으로 학습할 수 있지만, 입력 시퀀스에 충분한 과거 정보(Historical Information)가 존재하는 경우에도 중요한 장기 의존성(Long-Term Dependency)을 포착하지 못할 수 있다.

기울기 폭발 문제(Exploding Gradient Problem)는 반복적인 순환 변환(Recurrent Transformation)이 기울기의 크기를 과도하게 증폭시킬 때 발생한다. 이러한 상태는 불안정한 매개변수 갱신(Unstable Parameter Update), 급격하게 증가하는 손실값(Loss Value), 수치적 오버플로(Numerical Overflow)를 발생시킬 수 있다. 기울기 클리핑(Gradient Clipping)은 최적화 단계(Optimization Step) 이전에 기울기의 크기를 제한하기 위해 BPTT 과정에서 자주 적용된다. 기울기 클리핑은 수치적 안정성(Numerical Stability)을 향상시키지만, 기울기 소실의 근본적인 문제를 직접적으로 해결하지는 못한다.

전체 시간 역전파(Full Backpropagation Through Time, Full BPTT)는 순방향 계산(Forward Computation)과 역방향 계산 모두에서 전체 시퀀스(Complete Sequence)를 처리한다. 이러한 접근 방식은 기울기가 사용 가능한 모든 순환 단계를 통과하여 전파되도록 하며, 수치적 정밀도(Numerical Precision)의 범위 내에서 정의된 시퀀스 수준 목적 함수(Sequence-Level Objective)의 정확한 기울기(Exact Gradient)를 제공한다. 그러나 기울기 계산을 위해 중간 은닉 상태(Intermediate Hidden State)와 기타 계산값(Computational Value)을 일반적으로 유지해야 하므로, 긴 시퀀스에서는 전체 BPTT의 계산 비용이 점차 증가한다.

절단 시간 역전파(Truncated Backpropagation Through Time, TBPTT)는 기울기가 전파되는 시간 단계의 수를 제한함으로써 계산 및 메모리 요구사항(Computational and Memory Requirement)을 감소시킨다. 긴 시퀀스(Long Sequence)는 더 짧은 처리 구간(Processing Segment)으로 분할되며, 역방향 계산은 선택된 시간 범위(Temporal Horizon)로 제한된다. 은닉 상태 정보(Hidden-State Information)는 구간 경계(Segment Boundary)를 넘어 계속 전달될 수 있지만, 계산 그래프의 확장(Computational Graph Growth)을 제어하기 위해 기울기 전파는 의도적으로 중단된다.

절단 길이(Truncation Length)는 학습 능력(Learning Capacity)과 계산 효율성(Computational Efficiency) 사이의 중요한 절충 관계(Trade-Off)를 결정한다. 짧은 절단 구간(Truncation Interval)은 메모리 사용량(Memory Consumption)과 역방향 계산 비용(Backward Computation Cost)을 감소시키지만, 시간적으로 멀리 떨어진 관측값에 대한 직접적인 기울기 기반 기여도 할당(Gradient-Based Credit Assignment)을 제한한다. 더 긴 구간은 더욱 광범위한 시간적 의존성(Temporal Dependency)에 접근할 수 있도록 하지만, 추가적인 계산 자원(Computational Resource)을 필요로 한다. 적절한 절단 길이는 응용 분야의 시간적 특성(Temporal Characteristic)과 사용 가능한 하드웨어 자원(Hardware Resource)에 따라 결정된다.

실제 딥러닝 프레임워크(Deep Learning Framework)에서 BPTT는 일반적으로 자동 미분(Automatic Differentiation)을 통해 구현된다. 순전파 과정에서 순환 연산(Recurrent Operation)은 계산 그래프 내부에 기록되며, 역전파 연산(Backward Operation)이 호출되면 프레임워크가 기울기를 자동으로 계산할 수 있도록 한다. 그럼에도 불구하고 개발자는 구현된 학습 절차(Training Procedure)가 의도한 방식으로 동작하도록 은닉 상태 초기화(Hidden-State Initialization), 기울기 누적(Gradient Accumulation), 계산 그래프 경계(Computational Graph Boundary), 매개변수 갱신을 올바르게 관리해야 한다.

TBPTT를 구현할 때 은닉 상태는 일반적으로 선택된 구간 경계에서 이전 계산 그래프로부터 분리(Detachment)된다. 이러한 분리는 은닉 상태의 수치적 값(Numerical Value)을 유지하면서 기울기가 이전 구간으로 전파되는 것을 방지한다. 상태 연속성(State Continuity)과 기울기 연속성(Gradient Continuity) 사이의 이러한 구분은 매우 중요하다. 이를 통해 순환 신경망은 무한히 확장되는 역방향 계산 그래프(Backward Computational Graph)를 유지하지 않고도 순방향 계산 과정에서 과거 문맥(Historical Context)을 유지할 수 있다.

배치 처리(Batch Processing)는 가변 길이 시퀀스(Variable-Length Sequence)에 BPTT를 적용할 때 추가적인 고려사항을 발생시킨다. 인위적으로 추가된 시퀀스 위치가 의도하지 않은 예측 오차나 상태 전이(State Transition)에 기여하지 않도록 패딩(Padding)과 마스킹(Masking)을 적절하게 처리해야 한다. 유효한 관측값(Valid Observation)에 대한 손실 정규화(Loss Normalization)는 서로 다른 시퀀스 길이를 포함하는 배치 사이의 일관성(Consistency)을 향상시킬 수도 있다. 이러한 구현 세부사항(Implementation Detail)은 기울기 정확도(Gradient Accuracy), 학습 안정성(Training Stability), 전체 모델 성능(Model Performance)에 영향을 미친다.

BPTT의 효과성(Effectiveness)은 적절한 가중치 초기화(Weight Initialization), 기울기 클리핑(Gradient Clipping), 학습률 스케줄링(Learning-Rate Scheduling), 정규화(Regularization)를 통해 향상될 수 있다. 순환 가중치 행렬에 대한 직교 초기화(Orthogonal Initialization)는 적절한 조건에서 기울기의 크기를 유지하는 데 도움을 줄 수 있으며, 적응형 최적화 알고리즘(Adaptive Optimization Algorithm)은 매개변수 갱신 동작(Parameter-Update Behavior)을 개선할 수 있다. 그러나 이러한 기법은 성공적인 장기 학습(Long-Term Learning)을 모든 상황에서 보장할 수 없으며, 특히 기존 RNN 아키텍처가 복잡한 시간적 의존성을 처리하는 경우에는 더욱 그렇다.

시간 역전파(Backpropagation Through Time)에 대한 이해는 순환 신경망의 학습 동작(Training Behavior)과 아키텍처적 한계(Architectural Limitation)를 연구하는 데 필수적이다. BPTT는 재귀적 상태 전이(Recursive State Transition)와 기울기 기반 최적화(Gradient-Based Optimization)를 연결하며, 과거 계산(Historical Computation)이 미래 예측 오차(Future Prediction Error)에 어떤 영향을 미치는지를 보여준다. 이러한 수학적 원리(Mathematical Principle)는 기본 순환 신경망(Vanilla RNN)을 구현하고, 순환 신경망의 학습 문제(Recurrent Training Challenge)를 분석하며, 장단기 기억 신경망(Long Short-Term Memory, LSTM)과 게이트 순환 유닛(Gated Recurrent Unit, GRU) 아키텍처가 시간적 정보 전파(Temporal Information Propagation)와 기울기 전파(Gradient Propagation)를 어떻게 개선하는지를 이해하기 위한 기반을 제공한다.

## 02.04 Vanilla RNN Implementation [w/Code]

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

기본 순환 신경망(Vanilla Recurrent Neural Network, Vanilla RNN)의 구현(Implementation)은 순환 계산(Recurrent Computation)의 수학적 원리(Mathematical Principle)를 실행 가능한 신경망 아키텍처(Executable Neural Network Architecture)로 변환하는 과정이다. 기본 순환 신경망은 순환 신경망의 가장 단순한 형태로, 순차 관측값(Sequential Observation)이 처리됨에 따라 반복적으로 갱신되는 은닉 상태(Hidden State)를 포함한다. 이러한 구현은 시간적 표현 학습(Temporal Representation Learning)과 순환 최적화(Recurrent Optimization)를 이해하기 위한 실질적인 기반을 제공한다.

구현 과정(Implementation Process)은 신경망의 아키텍처 차원(Architectural Dimension)을 정의하는 것에서 시작한다. 이러한 차원에는 입력 특징 크기(Input Feature Size), 은닉 크기(Hidden Size), 출력 크기(Output Size), 순환 계층의 수(Number of Recurrent Layers)가 포함된다. 입력 크기는 개별 관측값의 차원(Dimensionality)에 대응하며, 은닉 크기는 내부 상태 표현(Internal State Representation)의 용량(Capacity)을 결정한다. 출력 크기는 목표 예측 작업(Target Prediction Task)의 요구사항에 따라 선택된다.

순차 데이터(Sequential Data)는 신경망에 입력되기 전에 적절한 텐서 표현(Tensor Representation)으로 구성되어야 한다. 일반적으로 사용되는 배치 중심 입력 형식(Batch-Oriented Input Format)은 (B, T, D)이며, 여기서 B는 배치 크기(Batch Size), T는 시퀀스 길이(Sequence Length), D는 입력 특징 차원(Input Feature Dimension)을 나타낸다. 이러한 표현 방식은 각 시퀀스 내부의 관측값에 대한 시간적 순서(Temporal Ordering)를 유지하면서 여러 독립적인 시퀀스를 동시에 처리할 수 있도록 한다.

기본 순환 신경망의 핵심적인 학습 가능 매개변수(Trainable Parameter)에는 입력-은닉 가중치 행렬(Input-to-Hidden Weight Matrix), 은닉-은닉 가중치 행렬(Hidden-to-Hidden Weight Matrix), 은닉 상태 편향 벡터(Hidden-State Bias Vector)가 포함된다. 별도의 출력 변환(Output Transformation)이 필요한 경우 추가적인 은닉-출력 가중치 행렬(Hidden-to-Output Weight Matrix)과 출력 편향 벡터(Output Bias Vector)가 도입된다. 이러한 매개변수는 순전파(Forward Propagation)와 역방향 기울기 계산(Backward Gradient Computation) 전체에서 수학적 일관성(Mathematical Consistency)을 보장하도록 적절한 차원으로 초기화되어야 한다.

가중치 초기화(Weight Initialization)는 순환 신경망의 초기 동작(Initial Behavior)과 학습 안정성(Training Stability)에 상당한 영향을 미친다. 입력-은닉 가중치는 자비에 초기화(Xavier Initialization)를 사용하여 초기화할 수 있으며, 순환 가중치(Recurrent Weight)에는 직교 초기화(Orthogonal Initialization)가 유용할 수 있다. 편향 매개변수(Bias Parameter)는 일반적으로 0으로 초기화된다. 적절한 초기화는 활성화 값의 크기(Activation Magnitude)를 제어하고 학습 초기 단계에서 불안정한 은닉 상태 전이(Unstable Hidden-State Transition)가 발생할 가능성을 줄이는 데 도움을 준다.

순환 계산이 시작되기 전에 초기 은닉 상태(Initial Hidden State)가 설정되어야 한다. 일반적인 배치 중심 구현(Batch-Oriented Implementation)에서 초기 은닉 상태는 차원이 (B, H)인 영 텐서(Zero Tensor)로 표현되며, 여기서 H는 은닉 크기를 나타낸다. 이러한 텐서는 신경망 입력과 동일한 수치 데이터 유형(Numerical Data Type) 및 계산 장치(Computing Device)를 사용해야 한다. 또는 문맥 연속성(Contextual Continuity)이 필요한 경우 학습 가능한 초기 상태(Learned Initial State)나 이전에 계산된 은닉 상태(Previously Computed Hidden State)를 사용할 수 있다.

기본 순환 신경망의 핵심적인 순방향 계산(Forward Computation)은 순환 상태 전이 방정식(Recurrent State Transition Equation) hₜ = tanh(Wₓₕxₜ + Wₕₕhₜ₋₁ + bₕ)를 사용하여 구현된다. 각 시간 단계(Time Step)에서 현재 입력(Current Input)과 이전 은닉 상태(Previous Hidden State)는 각각 별도의 선형 변환(Linear Transformation)을 수행한다. 변환 결과는 편향 벡터와 결합된 후 비선형 활성화 함수(Nonlinear Activation Function)를 통과하여 갱신된 은닉 상태(Updated Hidden State)를 생성하며, 해당 상태는 다음 계산 단계(Computational Step)로 전달된다.

기본 순환 신경망을 처음부터 구현(Implementation from Scratch)하는 경우, 순환 계산은 일반적으로 시퀀스 차원(Sequence Dimension)에 대한 명시적 반복문(Explicit Loop)을 사용하여 구성된다. 각 반복 단계(Iteration)에서 현재 시간 단계에 해당하는 입력을 추출하고, 공유 신경망 매개변수(Shared Network Parameter)를 사용하여 은닉 상태를 갱신한다. 생성된 은닉 상태는 하나의 데이터 집합(Collection)에 저장될 수 있으며, 이후 전체 은닉 상태 출력 시퀀스(Hidden-State Output Sequence)를 나타내는 텐서로 결합된다.

명시적 시간 반복문(Explicit Temporal Loop)을 사용하면 순환 계산을 투명하게 표현할 수 있다. 개발자는 중간 은닉 상태(Intermediate Hidden State)를 직접 검사하고, 상태 전이 메커니즘(State Transition Mechanism)을 수정하며, 개별 시간 단계에서 사용자 정의 처리 로직(Customized Processing Logic)을 도입할 수 있다. 그러나 프로그래밍 언어 수준(Programming-Language Level)에서 구현된 반복문은 현대적인 딥러닝 프레임워크(Deep Learning Framework)가 제공하는 최적화된 순환 연산(Optimized Recurrent Operation)과 비교하여 추가적인 실행 오버헤드(Execution Overhead)를 발생시킬 수 있다.

출력 생성 메커니즘(Output Generation Mechanism)은 의도된 학습 작업(Learning Task)에 따라 달라진다. 다대일 아키텍처(Many-to-One Architecture)에서는 마지막 유효 은닉 상태(Final Valid Hidden State)가 출력 계층(Output Layer)으로 전달되어 전체 시퀀스에 대한 단일 예측값(Single Prediction)을 생성한다. 다대다 아키텍처(Many-to-Many Architecture)에서는 여러 은닉 상태에 출력 변환을 적용한다. 이러한 구성은 시퀀스 분류(Sequence Classification), 시계열 예측(Time Series Forecasting), 시간 정렬 시퀀스 레이블링(Time-Aligned Sequence Labeling)과 같은 응용 분야를 지원한다.

출력 계층은 일반적으로 zₜ = Wₕᵧhₜ + bᵧ로 표현되는 선형 변환(Linear Transformation)을 수행한다. 분류 작업(Classification Task)에서는 생성된 로짓(Logit)을 적절한 활성화 함수(Activation Function)를 사용하여 확률(Probability)로 변환할 수 있다. 내부적으로 로그 소프트맥스 계산(Log-Softmax Computation)을 수행하는 교차 엔트로피 손실 구현(Cross-Entropy Loss Implementation)을 사용하는 경우에는 변환되지 않은 원시 로짓(Raw Logit)을 직접 입력해야 한다. 회귀 작업(Regression Task)에서는 일반적으로 추가적인 비선형 변환 없이 연속적인 수치 예측값(Continuous Numerical Prediction)을 생성한다.

현대적인 딥러닝 프레임워크는 기본 순환 신경망의 구현을 단순화하는 내장 순환 계층(Built-in Recurrent Layer)을 제공한다. 파이토치(PyTorch)의 torch.nn.RNN 모듈(Module)은 설정 가능한 입력 크기, 은닉 크기, 순환 계층 수, 활성화 함수, 양방향 처리(Bidirectional Processing)를 지원한다. 텐서플로(TensorFlow)와 케라스(Keras)는 SimpleRNN 계층을 통해 유사한 기능을 제공하며, 개발자가 모든 상태 전이를 수동으로 구현하지 않고도 순환 아키텍처(Recurrent Architecture)를 구성할 수 있도록 한다.

셀 수준 구현(Cell-Level Implementation)은 개별 순환 연산(Individual Recurrent Operation)에 대한 더욱 높은 제어 능력을 제공한다. 파이토치는 torch.nn.RNNCell을 제공하며, 케라스는 SimpleRNNCell을 제공한다. 이러한 구성 요소는 전체 시퀀스를 자동으로 처리하는 대신 단일 은닉 상태 전이(Single Hidden-State Transition)를 수행한다. 셀 수준 인터페이스(Cell-Level Interface)는 교육용 실험(Educational Experiment), 사용자 정의 순환 아키텍처(Customized Recurrent Architecture), 스트리밍 추론(Streaming Inference), 은닉 상태 관리(Hidden-State Management)에 대한 명시적 제어(Explicit Control)가 필요한 응용 분야에서 특히 유용하다.

순환 계층에서 생성되는 출력 텐서(Output Tensor)는 일반적으로 여러 시간 단계에 대응하는 은닉 표현(Hidden Representation)을 포함한다. 배치 우선 구성(Batch-First Configuration)을 사용하는 단일 계층 단방향 RNN(Single-Layer Unidirectional RNN)에서 출력 시퀀스(Output Sequence)의 차원은 (B, T, H)이다. 최종 은닉 상태(Final Hidden State)는 별도로 반환되며, 순환 계층과 처리 방향(Direction)을 나타내는 추가적인 차원을 포함할 수 있다. 이러한 텐서 구조(Tensor Structure)를 이해하는 것은 순환 계층을 후속 신경망 구성 요소(Downstream Neural Network Component)와 연결하는 데 필수적이다.

학습 절차(Training Procedure)는 순차 관측값의 배치에 대해 순전파를 수행하고 대응하는 예측값을 생성하는 것으로 시작한다. 적절한 손실 함수(Loss Function)는 예측값과 목표값(Target Value) 사이의 차이(Discrepancy)를 측정한다. 교차 엔트로피 손실(Cross-Entropy Loss)은 분류 작업에서 일반적으로 사용되며, 회귀 및 예측 응용 분야에서는 통계적 요구사항(Statistical Requirement)과 운영 요구사항(Operational Requirement)에 따라 평균 제곱 오차(Mean Squared Error, MSE) 또는 평균 절대 오차(Mean Absolute Error, MAE)를 선택할 수 있다.

시간 역전파(Backpropagation Through Time, BPTT)는 순환 계산에 참여하는 학습 가능한 매개변수의 기울기(Gradient)를 계산하기 위해 사용된다. 자동 미분(Automatic Differentiation)을 지원하는 프레임워크에서는 순전파 과정에서 계산 그래프(Computational Graph)가 구성되며, 역전파 연산(Backward Operation)은 연속적인 시간 단계에 걸쳐 기울기를 자동으로 전파한다. 이를 통해 각각의 순환 매개변수(Recurrent Parameter)에 대한 기울기 방정식(Gradient Equation)을 수동으로 유도하고 구현할 필요가 없어진다.

일반적인 학습 반복 단계(Training Iteration)에는 이전에 누적된 기울기 초기화(Gradient Clearing), 순전파 실행(Forward Propagation Execution), 손실 계산(Loss Calculation), 역전파 수행(Backward Propagation), 모델 매개변수 갱신(Model Parameter Update)이 포함된다. 파이토치에서 이러한 연산은 일반적으로 optimizer.zero_grad(), model(inputs), loss.backward(), optimizer.step()에 대응한다. 올바른 실행 순서(Execution Order)를 유지하는 것은 의도하지 않은 기울기 누적(Gradient Accumulation)을 방지하고 일관된 매개변수 최적화(Parameter Optimization)를 보장하는 데 필수적이다.

순환 아키텍처는 기울기 폭발(Exploding Gradient)에 취약하기 때문에 기본 순환 신경망의 학습 과정에는 기울기 클리핑(Gradient Clipping)이 자주 포함된다. 역전파가 완료된 후 최적화 알고리즘(Optimization Algorithm)이 매개변수를 갱신하기 전에 전체 기울기 노름(Gradient Norm)을 사전에 정의된 최댓값(Predefined Maximum Value)으로 제한할 수 있다. 파이토치에서는 torch.nn.utils.clip_grad_norm\\_()을 사용하여 이러한 연산을 수행할 수 있으며, 순방향 계산을 변경하지 않고 불안정한 매개변수 갱신(Unstable Parameter Update)을 줄이는 데 도움을 준다.

가변 길이 시퀀스 처리(Variable-Length Sequence Handling)는 또 다른 중요한 구현 고려사항(Implementation Consideration)이다. 서로 다른 길이의 시퀀스는 균일한 배치 차원(Uniform Batch Dimension)을 구성하기 위해 일반적으로 패딩(Padding)된다. 그러나 패딩 위치(Padding Position)가 의도하지 않은 손실에 기여하거나 마지막 유효 은닉 표현(Final Valid Hidden Representation)을 변경해서는 안 된다. 마스킹 메커니즘(Masking Mechanism)이나 압축 시퀀스 유틸리티(Packed-Sequence Utility)를 사용하여 순환 계산과 예측 평가(Prediction Evaluation)가 각 시퀀스의 실제 길이(Actual Sequence Length)를 적절하게 반영하도록 할 수 있다.

상태 유지형 순환 처리(Stateful Recurrent Processing)를 구현할 때는 은닉 상태 관리가 특히 중요해진다. 독립적인 학습 시퀀스(Independent Training Sequence)의 경우 의도하지 않은 정보 전달(Unintended Information Transfer)을 방지하기 위해 일반적으로 시퀀스 경계(Sequence Boundary)에서 은닉 상태를 초기화해야 한다. 연속적인 시계열(Continuous Time Series)이나 스트리밍 응용 분야(Streaming Application)에서는 은닉 상태를 연속적인 처리 구간(Processing Segment) 사이에서 유지할 수 있다. 절단 시간 역전파(Truncated Backpropagation Through Time, TBPTT)를 사용하는 경우에는 적절한 경계에서 이러한 상태를 이전 계산 그래프로부터 분리(Detachment)해야 한다.

모델 검증(Model Validation)은 학습 데이터셋(Training Dataset)으로부터 적절하게 분리된 순차 관측값을 사용하여 수행해야 한다. 시계열 응용 분야(Time Series Application)에서는 미래 정보가 과거 학습 샘플로 유출되는 데이터 누출(Data Leakage)을 방지하기 위해 시간 순서 기반 분할(Chronological Splitting)이 필요한 경우가 많다. 검증 절차(Validation Procedure)는 예측 정확도(Prediction Accuracy), 손실 수렴(Loss Convergence), 은닉 상태 동작(Hidden-State Behavior), 시퀀스 길이에 대한 민감도(Sensitivity to Sequence Length)를 평가해야 한다. 이러한 측정은 과적합(Overfitting)과 순환 학습 불안정성(Recurrent Training Instability)을 식별하는 데 도움을 준다.

기본 순환 신경망 구현의 디버깅(Debugging)에는 텐서 차원(Tensor Dimension), 매개변수 초기화(Parameter Initialization), 은닉 상태 전이(Hidden-State Transition), 기울기 크기(Gradient Magnitude)에 대한 세심한 검사가 필요하다. 일반적인 구현 오류(Implementation Error)에는 잘못된 시퀀스 순서(Incorrect Sequence Ordering), 호환되지 않는 텐서 형태(Incompatible Tensor Shape), 의도하지 않은 은닉 상태 재사용(Unintended Hidden-State Reuse), 부적절한 손실 계산(Improper Loss Calculation)이 포함된다. 소규모 합성 데이터셋(Small Synthetic Dataset)과 결정론적 테스트 시퀀스(Deterministic Test Sequence)는 복잡한 실제 데이터셋(Real-World Dataset)에 신경망을 적용하기 전에 수학적 정확성(Mathematical Correctness)을 검증하는 데 유용한 환경을 제공한다.

기본 순환 신경망 구현의 계산 효율성(Computational Efficiency)은 시퀀스 길이, 은닉 크기, 배치 크기, 하드웨어 특성(Hardware Characteristic)에 따라 달라진다. 독립적인 시퀀스는 병렬 처리(Parallel Processing)가 가능하지만, 연속적인 은닉 상태 전이는 시간적 의존성(Temporal Dependency)을 유지한다. 최적화된 프레임워크 구현(Optimized Framework Implementation)은 특화된 계산 커널(Specialized Computational Kernel)을 통해 실행 오버헤드를 줄일 수 있지만, 기존 순환 아키텍처에 내재된 순차적 의존성(Sequential Dependency)을 완전히 제거할 수는 없다.

기본 순환 신경망의 구현은 수학적 이론(Mathematical Theory)과 실제 순차 학습(Practical Sequential Learning)을 연결하는 필수적인 가교 역할을 수행한다. 비교적 단순한 아키텍처를 통해 개발자는 통제된 환경(Controlled Environment)에서 순환 상태 전이(Recurrent State Transition), 매개변수 공유(Parameter Sharing), 자동 미분(Automatic Differentiation), 시간적 최적화(Temporal Optimization)를 연구할 수 있다. 또한 이러한 구현은 장단기 기억 신경망(Long Short-Term Memory, LSTM)과 게이트 순환 유닛(Gated Recurrent Unit, GRU)을 포함하는 더욱 발전된 순환 아키텍처를 비교 가능한 학습 및 배포 조건(Comparable Training and Deployment Condition)에서 평가하기 위한 실질적인 기준 모델(Practical Baseline)을 확립한다.

## 02.05 Training Challenges

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

순환 신경망(Recurrent Neural Network, RNN)의 학습에는 재귀적 계산 구조(Recursive Computational Structure)와 시간적 의존성(Temporal Dependency)에서 비롯되는 여러 근본적인 문제가 존재한다. 순전파 신경망(Feedforward Neural Network)과 달리, 순환 아키텍처(Recurrent Architecture)는 연속적인 시간 단계(Time Step)에 걸쳐 공유된 변환(Shared Transformation)을 반복적으로 적용한다. 이러한 반복은 기울기 전파(Gradient Propagation), 수치적 안정성(Numerical Stability), 과거 정보 유지(Historical Information Retention)에 어려움을 발생시키며, 특히 길거나 복잡한 순차 관측값(Sequential Observation)을 학습할 때 더욱 두드러진다.

기존 RNN과 관련된 주요 학습 문제(Training Challenge)는 기울기 소실 문제(Vanishing Gradient Problem), 기울기 폭발 문제(Exploding Gradient Problem), 장기 의존성 학습(Long-Term Dependency Learning)의 어려움이다. 이러한 문제들은 서로 밀접하게 관련되어 있지만, 순환 학습(Recurrent Learning)의 서로 다른 측면을 나타낸다. 기울기 소실은 학습 신호(Learning Signal)를 약화시키고, 기울기 폭발은 매개변수 최적화(Parameter Optimization)를 불안정하게 만들며, 장기 의존성 문제는 과거 정보의 효과적인 활용을 제한한다.

이러한 문제들은 주로 시간 역전파(Backpropagation Through Time, BPTT)의 수학적 특성(Mathematical Property)에서 비롯된다. 역전파(Backward Propagation) 과정에서 기울기는 일련의 순환 상태 전이(Recurrent State Transition)를 통해 전달된다. 각각의 상태 전이는 순환 가중치 행렬(Recurrent Weight Matrix)과 활성화 함수의 도함수(Activation Function Derivative)를 포함하는 곱셈 연산을 발생시킨다. 수많은 시간 단계에 걸친 반복적인 곱셈(Repeated Multiplication)은 기울기 신호(Gradient Signal)의 크기와 방향을 상당히 변화시킬 수 있다.

기울기 소실 문제(Vanishing Gradient Problem)는 기울기가 시간 차원(Temporal Dimension)을 따라 역방향으로 전파되면서 그 크기가 점진적으로 감소할 때 발생한다. 연속적인 순환 변환(Recurrent Transformation)이 기울기 벡터(Gradient Vector)를 지속적으로 축소하면, 이전 관측값(Earlier Observation)이 매개변수 갱신(Parameter Update)에 기여하는 정도가 점차 작아진다. 결과적으로 시간적으로 멀리 떨어진 단계의 정보가 예측 목적(Prediction Objective)과 관련되어 있더라도 신경망은 해당 단계로부터 충분한 학습 신호를 전달받지 못할 수 있다.

기울기 소실의 수학적 메커니즘(Mathematical Mechanism)은 순환 야코비안 행렬(Recurrent Jacobian Matrix)의 곱을 통해 이해할 수 있다. Jₜ가 시간 단계 t에서의 국소 상태 전이 야코비안(Local State-Transition Jacobian)을 나타낸다면, 이전 은닉 상태(Earlier Hidden State)에 대한 이후 은닉 상태(Later Hidden State)의 미분은 이러한 행렬들의 곱으로 구성된다. 행렬의 노름(Matrix Norm)이 지속적으로 1보다 작은 경우, 시간적 거리(Temporal Distance)가 증가함에 따라 결과적인 미분값의 크기는 지수적으로 감소(Exponential Decay)할 수 있다.

활성화 함수(Activation Function)는 기울기 소실의 심각도(Severity)를 결정하는 데 중요한 역할을 수행한다. 기본 순환 신경망(Vanilla RNN)에서 일반적으로 사용되는 쌍곡 탄젠트 함수(Hyperbolic Tangent Function, Tanh)의 도함수는 tanh′(z) = 1 − tanh²(z)로 표현된다. 활성화 값(Activation Value)이 포화 영역(Saturation Region)에 접근하면 도함수는 0에 가까워진다. 따라서 포화된 순환 유닛(Saturated Recurrent Unit)을 반복적으로 통과하는 전파 과정은 연속적인 시간 단계에 걸쳐 학습 신호의 강도(Learning Signal Strength)를 감소시킨다.

기울기 소실의 영향은 예측이 시퀀스의 훨씬 이전에 발생한 관측값에 의존하는 경우 특히 명확하게 나타난다. 예를 들어, 언어 처리 모델(Language Processing Model)은 문장의 후반부에 등장하는 단어를 올바르게 해석하기 위해 문장 시작 부분의 정보를 필요로 할 수 있다. 마찬가지로 산업 모니터링 시스템(Industrial Monitoring System)은 최근 발생한 장비 고장(Equipment Failure)을 해당 고장이 관측 가능해지기 훨씬 이전의 시간 단계에서 발생한 미세한 운영 변화(Subtle Operational Change)와 연결해야 할 수 있다.

기울기 소실은 반드시 수치적 오류(Numerical Error)나 명확한 학습 실패(Training Failure)를 발생시키는 것은 아니기 때문에 식별하기 어려울 수 있다. 신경망이 주로 단기 패턴(Short-Term Pattern)을 학습하고 시간적으로 멀리 떨어진 문맥 정보(Distant Contextual Information)를 무시하는 상황에서도 학습 손실(Training Loss)은 감소할 수 있다. 서로 다른 시간적 위치(Temporal Position)에서 기울기 노름(Gradient Norm)을 모니터링하고, 은닉 상태 민감도(Hidden-State Sensitivity)를 검사하며, 다양한 시퀀스 길이(Sequence Length)에 대한 성능을 평가하면 이러한 잠재적인 한계(Hidden Limitation)를 발견하는 데 도움을 줄 수 있다.

기울기 폭발 문제(Exploding Gradient Problem)는 기울기 소실과 반대되는 동작을 나타낸다. 이는 반복적인 순환 변환이 계산 그래프(Computational Graph)를 따라 역방향으로 전파되는 기울기의 크기(Gradient Magnitude)를 증폭시킬 때 발생한다. 이러한 조건에서는 비교적 작은 예측 오차(Prediction Error)가 과도하게 큰 매개변수 기울기(Parameter Gradient)를 생성할 수 있으며, 최적화 알고리즘(Optimization Algorithm)이 불안정한 갱신(Unstable Update)을 수행하여 신경망을 유용한 매개변수 구성(Parameter Configuration)에서 벗어나게 할 수 있다.

기울기 폭발은 특정 벡터 방향(Vector Direction)을 증폭시키는 변환의 반복적인 곱셈과 수학적으로 관련되어 있다. 순환 신경망에서 이러한 동작은 순환 가중치 행렬, 활성화 함수의 도함수, 시간에 걸친 이들의 상호작용(Interaction)에 따라 달라진다. 큰 특잇값(Large Singular Value)이나 불리한 순환 야코비안 조합(Unfavorable Combination of Recurrent Jacobians)은 개별 은닉 상태의 값이 제한된 수치 범위(Bounded Numerical Range) 내에 유지되는 경우에도 상당한 기울기 증폭(Gradient Amplification)을 발생시킬 수 있다.

기울기 폭발의 실제 증상(Practical Symptom)에는 학습 손실의 갑작스러운 증가, 불안정한 매개변수 값(Unstable Parameter Value), 과도한 기울기 노름(Excessive Gradient Norm), 수치적 오버플로(Numerical Overflow)가 포함된다. 심각한 경우 계산 연산(Computational Operation)은 무한대 값(Infinite Value)이나 NaN(Not a Number)으로 표현되는 정의되지 않은 수치적 결과(Undefined Numerical Result)를 생성할 수 있다. 이러한 실패는 학습을 완전히 중단시키거나, 매개변수가 순차 학습 데이터(Sequential Training Data) 내부의 의미 있는 관계를 더 이상 표현하지 못하는 모델을 생성할 수 있다.

기울기 폭발의 심각도는 가중치 초기화(Weight Initialization), 학습률(Learning Rate), 시퀀스 길이, 활성화 함수, 순환 아키텍처의 수치적 특성(Numerical Characteristic)에 영향을 받는다. 지나치게 큰 학습률은 더 큰 매개변수 갱신을 발생시킴으로써 불안정한 기울기(Unstable Gradient)의 영향을 더욱 증폭시킬 수 있다. 긴 시퀀스(Long Sequence)는 반복적인 증폭(Repeated Amplification)이 발생할 가능성을 증가시킬 수도 있지만, 실제 동작은 지속적으로 변화하는 순환 동역학(Recurrent Dynamics)에 따라 달라진다.

기울기 클리핑(Gradient Clipping)은 기울기 폭발을 제어하기 위해 가장 널리 사용되는 기법 중 하나이다. 이러한 방법은 최적화 알고리즘이 신경망 매개변수를 갱신하기 전에 기울기의 크기를 제한한다. 기울기 노름 클리핑(Gradient Norm Clipping)은 기울기 벡터의 노름이 사전에 정의된 임곗값(Predefined Threshold)을 초과할 때 전체적인 방향을 유지하면서 기울기 벡터의 크기를 재조정(Rescaling)한다. 이러한 기법은 최적화 안정성(Optimization Stability)을 향상시키지만, 기울기 소실로 인해 손실된 학습 신호를 직접적으로 복원하지는 못한다.

기울기 소실 문제와 기울기 폭발 문제는 동일한 순환 신경망 내부에서 동시에 존재할 수 있다. 기울기 벡터의 서로 다른 구성 요소(Component)는 순환 변환의 특성에 따라 서로 다른 수준의 축소(Contraction) 또는 증폭(Amplification)을 경험할 수 있다. 결과적으로 신경망은 특정 매개변수 방향(Parameter Direction)에서 불안정한 최적화(Unstable Optimization)를 나타내는 동시에, 다른 시간적 차원(Temporal Dimension)이나 표현 차원(Representational Dimension)에서는 의미 있는 학습 신호를 전파하지 못할 수 있다.

장기 의존성 문제(Long-Term Dependency Problem)는 상당한 시간적 거리로 분리된 관측값 사이의 관계를 학습하는 데 발생하는 어려움을 의미한다. 기존 RNN은 새로운 관측값을 통합하면서 과거 정보를 고정 차원의 은닉 상태(Fixed-Dimensional Hidden State)로 반복적으로 압축해야 한다. 시퀀스가 진행됨에 따라 관련된 과거 정보는 점진적으로 감쇠(Attenuation)되거나 덮어쓰기(Overwriting)될 수 있으며, 지속적으로 변화하는 내부 표현(Evolving Internal Representation)에서 해당 정보를 복원하기 어려워질 수 있다.

장기 의존성 학습(Long-Term Dependency Learning)은 순방향 정보 유지(Forward Information Retention)와 역방향 기여도 할당(Backward Credit Assignment)을 모두 포함한다. 순방향 계산(Forward Computation) 과정에서 신경망은 미래 예측(Future Prediction)과 관련된 정보를 보존해야 한다. 역방향 계산(Backward Computation) 과정에서는 기울기가 해당 정보를 인코딩(Encoding)하는 데 기여한 이전 연산까지 도달해야 한다. 성공적인 장기 학습(Long-Term Learning)을 위해서는 응용 분야에서 요구하는 시간적 거리 전체에 걸쳐 두 메커니즘이 모두 효과적으로 동작해야 한다.

장기 의존성을 유지하는 데 발생하는 어려움은 전체 시퀀스 길이(Total Sequence Length)에 의해서만 결정되지 않는다. 비교적 짧은 시퀀스에도 정밀한 정보 유지(Precise Information Retention)가 필요한 복잡한 의존성(Complex Dependency)이 포함될 수 있는 반면, 훨씬 긴 시퀀스는 국소적인 시간적 패턴(Local Temporal Pattern)만으로도 적절하게 모델링될 수 있다. 중요한 요소는 유효 의존성 길이(Effective Dependency Length)이며, 이는 과거 정보가 이후의 예측이나 의사결정(Decision-Making)에 영향을 미쳐야 하는 시간적 거리를 나타낸다.

은닉 크기(Hidden Size)를 증가시키면 기존 RNN의 표현 용량(Representational Capacity)을 향상시킬 수 있지만, 반드시 장기 의존성 문제를 해결하는 것은 아니다. 더 큰 은닉 상태는 정보를 인코딩하기 위한 추가적인 차원(Additional Dimension)을 제공하지만, 해당 정보가 시간에 따라 어떻게 변화하는지는 여전히 순환 변환에 의해 결정된다. 효과적인 정보 유지 메커니즘(Information Retention Mechanism)과 안정적인 기울기 전파(Stable Gradient Propagation)가 없다면 추가적인 표현 용량만으로는 시간적으로 멀리 떨어진 관계를 학습하기에 충분하지 않을 수 있다.

절단 시간 역전파(Truncated Backpropagation Through Time, TBPTT)는 장기 의존성을 학습할 때 또 다른 제약사항(Limitation)을 발생시킨다. 이러한 기법은 기울기 전파를 유한한 시간 윈도우(Finite Temporal Window)로 제한함으로써 계산 및 메모리 요구사항(Computational and Memory Requirement)을 감소시킨다. 그러나 절단 윈도우(Truncation Window) 외부의 관측값은 해당 정보가 은닉 상태에 부분적으로 유지되는 경우에도 분리된 순환 경로(Detached Recurrent Path)를 통해 이후 예측 오차로부터 직접적인 기울기 기여분(Direct Gradient Contribution)을 전달받을 수 없다.

순환 학습 문제에 대한 실질적인 평가(Practical Assessment)를 위해서는 전체 학습 손실(Aggregate Training Loss)과 검증 손실(Validation Loss)을 모니터링하는 것 이상의 과정이 필요하다. 지연 예측 작업(Delayed Prediction Task), 합성 메모리 벤치마크(Synthetic Memory Benchmark), 점진적으로 증가하는 시퀀스 길이를 포함하는 통제된 실험(Controlled Experiment)은 시간적 학습 능력(Temporal Learning Capacity)을 평가하는 데 도움을 줄 수 있다. 기울기 노름 모니터링(Gradient Norm Monitoring)과 은닉 상태 분석(Hidden-State Analysis)은 성능 한계(Performance Limitation)가 불안정한 최적화에서 비롯되는지 또는 불충분한 과거 정보 유지에서 비롯되는지를 판단하기 위한 추가적인 근거를 제공한다.

적절한 가중치 초기화, 기울기 클리핑, 학습률 조정(Learning-Rate Adjustment), 입력 정규화(Input Normalization), 신중하게 선택된 절단 길이(Truncation Length)는 기존 RNN의 학습 동작(Training Behavior)을 개선할 수 있다. 그럼에도 불구하고 이러한 기법들은 주로 순환 최적화(Recurrent Optimization)의 특정 측면을 해결하며, 아키텍처적 한계(Architectural Limitation)를 모든 상황에서 제거하지는 못한다. 이러한 기법의 효과성(Effectiveness)은 데이터셋의 특성(Dataset Characteristic), 요구되는 시간 범위(Required Temporal Horizon), 학습된 순환 변환의 수학적 특성에 따라 달라진다.

이러한 근본적인 한계(Fundamental Limitation)를 해결하기 위해 더욱 발전된 순환 아키텍처(Advanced Recurrent Architecture)가 개발되었다. 장단기 기억 신경망(Long Short-Term Memory, LSTM)은 정보 유지를 조절하는 전용 셀 상태(Dedicated Cell State)와 게이팅 메커니즘(Gating Mechanism)을 도입하며, 게이트 순환 유닛(Gated Recurrent Unit, GRU)은 과거 정보와 새롭게 생성된 표현(Newly Generated Representation) 사이의 균형을 제어한다. 이러한 아키텍처는 시간적 정보 전파(Temporal Information Propagation)와 기울기 전파를 위한 더욱 유연한 경로(Flexible Pathway)를 제공하지만, 무제한 메모리(Unlimited Memory)를 보장하는 것은 아니다.

순환 학습 문제(Recurrent Training Challenge)에 대한 이해는 적절한 아키텍처, 최적화 전략(Optimization Strategy), 평가 방법론(Evaluation Methodology)을 선택하는 데 필수적이다. 기울기 소실 문제는 시간적으로 멀리 떨어진 학습 신호의 손실(Loss of Distant Learning Signals)을 설명하고, 기울기 폭발 문제는 불안정한 순환 최적화의 위험성을 보여주며, 장기 의존성 문제는 시간적 정보 유지(Temporal Information Retention)의 한계를 강조한다. 이러한 문제들은 종합적으로 더욱 발전된 순환 아키텍처와 효과적인 시퀀스 모델링 기법(Sequence Modeling Technique)을 개발하기 위한 근본적인 동기(Motivation)를 형성한다.

## 02.06 Optimization Strategies

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

순환 신경망(Recurrent Neural Network, RNN)의 최적화 전략(Optimization Strategy)은 학습 안정성(Training Stability), 기울기 전파(Gradient Propagation), 수렴 동작(Convergence Behavior), 일반화 성능(Generalization Performance)을 향상시키기 위해 설계된다. 순환 아키텍처(Recurrent Architecture)는 연속적인 시간 단계(Time Step)에 걸쳐 공유된 변환(Shared Transformation)을 반복적으로 적용하기 때문에 기존 순전파 신경망(Feedforward Neural Network)과는 다른 최적화 문제(Optimization Challenge)를 나타낸다. 효과적인 최적화를 위해서는 기울기(Gradient), 매개변수 초기화(Parameter Initialization), 모델 복잡도(Model Complexity)를 신중하게 관리해야 한다.

기존 RNN의 세 가지 기본적인 최적화 전략은 기울기 클리핑(Gradient Clipping), 매개변수 초기화(Parameter Initialization), 정규화(Regularization)이다. 기울기 클리핑은 과도하게 큰 기울기를 제어하고, 초기화는 순환 계산(Recurrent Computation)에 유리한 조건을 설정하며, 정규화는 과적합(Overfitting)의 위험을 감소시킨다. 이러한 전략들은 순환 학습(Recurrent Learning)의 상호 보완적인 측면을 해결하며, 다양한 순차 데이터셋(Sequential Dataset)에서 더욱 신뢰할 수 있는 학습 동작(Training Behavior)을 달성하기 위해 자주 결합하여 사용된다.

기울기 클리핑은 주로 시간 역전파(Backpropagation Through Time, BPTT)와 관련된 기울기 폭발 문제(Exploding Gradient Problem)를 해결하기 위해 도입된다. 역전파(Backward Propagation) 과정에서 순환 야코비안 행렬(Recurrent Jacobian Matrix)의 반복적인 곱셈은 과도하게 큰 기울기를 생성할 수 있다. 이러한 기울기가 최적화 알고리즘(Optimization Algorithm)에 직접 전달되면 결과적인 매개변수 갱신(Parameter Update)이 학습을 불안정하게 만들고, 예측 오차(Prediction Error)를 증가시키거나 수치적 오버플로(Numerical Overflow)를 발생시킬 수 있다.

기울기 클리핑의 기본 원리(Fundamental Principle)는 학습 가능한 매개변수(Trainable Parameter)를 갱신하기 전에 기울기의 크기(Gradient Magnitude)를 제한하는 것이다. 순환 순방향 계산(Recurrent Forward Computation)이나 기반 손실 함수(Underlying Loss Function)를 수정하는 대신, 클리핑(Clipping)은 역전파 과정에서 생성된 기울기에 적용된다. 이러한 개입(Intervention)은 허용 가능한 수치 범위(Acceptable Numerical Range) 내의 기울기를 변경하지 않으면서 비정상적으로 큰 학습 신호(Learning Signal)의 영향을 감소시킨다.

기울기 노름 클리핑(Gradient Norm Clipping)은 순환 신경망에서 가장 일반적으로 사용되는 클리핑 방법 중 하나이다. g가 결합된 기울기 벡터(Combined Gradient Vector)를 나타내고 c가 양의 클리핑 임곗값(Positive Clipping Threshold)을 나타낸다면, 클리핑된 기울기(Clipped Gradient)는 g′ = g × min(1, c / ‖g‖)로 표현할 수 있으며, 기울기가 0인 경우에는 변경하지 않는다. 기울기 노름(Gradient Norm)이 임곗값을 초과하면 모든 기울기 구성 요소(Gradient Component)의 크기를 비례적으로 재조정(Proportional Rescaling)하여 원래 기울기 벡터의 방향을 유지한다.

기울기 값 클리핑(Gradient Value Clipping)은 개별 기울기 구성 요소를 사전에 정의된 수치 구간(Predefined Numerical Interval)으로 제한하는 대안적인 접근 방식(Alternative Approach)을 제공한다. 각각의 구성 요소는 −c와 +c와 같은 최솟값(Minimum Value)과 최댓값(Maximum Value) 사이로 독립적으로 제한된다. 이러한 방법은 계산적으로 단순하지만, 서로 다른 구성 요소가 서로 다른 크기로 클리핑될 수 있기 때문에 전체적인 기울기 방향(Gradient Direction)을 변경할 수 있다. 따라서 순환 최적화(Recurrent Optimization)에서는 기울기 노름 클리핑이 자주 선호된다.

적절한 클리핑 임곗값(Clipping Threshold)을 선택하기 위해서는 모델 아키텍처(Model Architecture), 손실 정규화(Loss Normalization), 시퀀스 길이(Sequence Length), 배치 크기(Batch Size), 최적화 동작(Optimization Behavior)을 고려해야 한다. 지나치게 높은 임곗값은 불안정한 매개변수 갱신(Unstable Parameter Update)을 방지하지 못할 수 있으며, 지나치게 낮은 임곗값은 유용한 학습 신호를 억제할 수 있다. 클리핑 이전의 기울기 노름을 모니터링하면 선택된 임곗값이 수치적 안정성(Numerical Stability)과 학습 효과성(Learning Effectiveness) 사이에서 적절한 균형(Balance)을 제공하는지 판단하는 데 도움이 된다.

실제 구현(Practical Implementation)에서 기울기 클리핑은 역전파가 완료된 후 최적화 알고리즘이 모델 매개변수(Model Parameter)를 갱신하기 전에 적용된다. 파이토치(PyTorch)는 기울기 노름 클리핑을 위한 torch.nn.utils.clip_grad_norm\\_()과 구성 요소별 클리핑(Component-Wise Clipping)을 위한 torch.nn.utils.clip_grad_value\\_()을 제공한다. 혼합 정밀도 학습(Mixed-Precision Training)을 사용하는 경우에는 임곗값이 기울기의 실제 수치적 크기(Actual Numerical Magnitude)에 대응하도록 일반적으로 클리핑 이전에 스케일링된 기울기(Scaled Gradient)의 스케일을 복원(Unscaling)해야 한다.

기울기 클리핑은 기울기 폭발을 제어하는 데 효과적이지만, 기울기 소실 문제(Vanishing Gradient Problem)를 직접적으로 해결하지는 못한다. 클리핑은 과도하게 큰 기울기의 크기를 감소시키지만, 시간적 전파(Temporal Propagation) 과정에서 이미 약화된 학습 신호를 복원할 수는 없다. 또한 빈번하거나 과도한 클리핑(Frequent or Severe Clipping)은 초기화, 학습률(Learning Rate), 입력 스케일링(Input Scaling), 순환 아키텍처와 관련된 근본적인 문제(Underlying Problem)가 존재한다는 것을 나타낼 수 있으며, 이에 대한 추가적인 조사가 필요하다.

매개변수 초기화(Parameter Initialization)는 순환 학습이 시작되는 초기 수치 조건(Initial Numerical Condition)을 설정한다. 순환 가중치 행렬(Recurrent Weight Matrix)은 시간에 걸쳐 반복적으로 적용되기 때문에 초기 특성(Initial Property)이 은닉 상태 동역학(Hidden-State Dynamics)과 기울기 전파에 상당한 영향을 미칠 수 있다. 부적절한 초기화(Poor Initialization)는 최적화 알고리즘이 유용한 시간적 표현(Temporal Representation)을 발견하기도 전에 활성화 포화(Activation Saturation), 불안정한 상태 전이(Unstable State Transition), 약화된 학습 신호(Weak Learning Signal)를 발생시킬 수 있다.

자비에 초기화(Xavier Initialization)는 글로럿 초기화(Glorot Initialization)라고도 하며, 입력-은닉 가중치 행렬(Input-to-Hidden Weight Matrix)과 은닉-출력 가중치 행렬(Hidden-to-Output Weight Matrix)에 일반적으로 사용된다. 이러한 방법은 변환의 입력 차원(Input Dimension)과 출력 차원(Output Dimension)에 따라 초기 가중치 분포(Initial Weight Distribution)를 선택한다. 그 목적은 계산 계층(Computational Layer) 전체에 걸쳐 활성화 분산(Activation Variance)과 기울기 분산(Gradient Variance)을 대략적으로 일정하게 유지하는 것이며, 쌍곡 탄젠트 활성화 함수(Hyperbolic Tangent Activation Function, Tanh)를 사용하는 순환 신경망에 적절한 초기 조건(Starting Condition)을 제공한다.

직교 초기화(Orthogonal Initialization)는 순환 가중치 행렬과 특히 밀접하게 관련된다. 직교 행렬(Orthogonal Matrix)은 선형 변환(Linear Transformation)에서 벡터의 유클리드 노름(Euclidean Norm)을 보존하므로 반복적인 순환 계산에 유리한 초기 조건을 제공한다. 은닉-은닉 가중치(Hidden-to-Hidden Weight)에 적용되는 경우 직교 초기화는 초기 기울기 축소(Gradient Contraction) 또는 증폭(Gradient Amplification)을 감소시킬 수 있다. 그러나 비선형 활성화 함수의 도함수(Nonlinear Activation Derivative)와 이후의 매개변수 갱신으로 인해 이러한 특성이 전체 학습 과정에서 유지되지 않을 수 있다.

항등 초기화(Identity Initialization)는 순환 상태 동역학(Recurrent State Dynamics)을 제어하기 위한 또 다른 전략이며, 특히 정류 선형 유닛(Rectified Linear Unit, ReLU) 활성화 함수를 사용하는 순환 신경망과 관련된다. 순환 가중치 행렬을 항등 행렬(Identity Matrix)로 초기화하면 양의 값을 가지는 은닉 상태 구성 요소(Positive Hidden-State Component)가 즉각적인 크기 조정(Scaling) 없이 연속적인 선형 변환을 통과할 수 있다. 그럼에도 불구하고 이러한 전략의 효과성은 활성화 동작(Activation Behavior), 입력 특성(Input Characteristic), 최적화 조건(Optimization Condition)에 따라 달라지며, 안정적인 장기 학습(Stable Long-Term Learning)을 보장하지는 않는다.

편향 초기화(Bias Initialization)는 순환 신경망의 초기 동작(Initial Behavior)에도 영향을 미친다. 기존 기본 순환 신경망(Vanilla RNN)에서는 은닉 상태 편향(Hidden-State Bias)과 출력 편향(Output Bias)을 일반적으로 0으로 초기화한다. 이러한 접근 방식은 순환 변환(Recurrent Transformation)에 불필요한 초기 오프셋(Initial Offset)이 도입되는 것을 방지한다. 초기 은닉 상태(Initial Hidden State)도 많은 응용 분야에서 마찬가지로 0으로 초기화되지만, 시퀀스들이 일관된 문맥적 또는 운영상의 시작 조건(Contextual or Operational Starting Condition)을 공유하는 경우 학습 가능한 초기 상태(Learned Initial State)가 유용한 유연성(Flexibility)을 제공할 수 있다.

초기화와 활성화 함수 사이의 관계(Relationship)는 신중하게 고려되어야 한다. 쌍곡 탄젠트 활성화 함수는 활성화 이전 값의 크기(Preactivation Magnitude)가 과도하게 클 때 포화(Saturation)되어 작은 도함수(Weak Derivative)를 생성할 수 있다. ReLU 활성화 함수는 양의 영역에서 포화되지 않지만, 제한되지 않는 상태 크기(Unbounded State Magnitude)나 비활성 유닛(Inactive Unit)을 발생시킬 수 있다. 따라서 초기화 전략(Initialization Strategy)은 활성화 함수와 순환 상태 전이(Recurrent State Transition)에서 예상되는 수치적 동작(Numerical Behavior)에 따라 선택되어야 한다.

정규화(Regularization)는 순환 신경망 학습과 관련된 일반화 문제(Generalization Challenge)를 해결한다. 모델이 학습 손실(Training Loss)을 성공적으로 최소화하더라도 관측된 시퀀스에 과도하게 특화(Excessive Specialization)되어 이전에 관측되지 않은 데이터(Unseen Data)에서 신뢰할 수 있는 성능을 나타내지 못할 수 있다. 정규화 기법(Regularization Technique)은 모델 복잡도를 제한하고, 학습 데이터에 특화된 패턴(Training-Specific Pattern)에 대한 민감도(Sensitivity)를 감소시키며, 더욱 강건한 시간적 표현(Robust Temporal Representation)의 형성을 유도한다.

가중치 정규화(Weight Regularization)는 학습 가능한 매개변수에 추가적인 페널티(Penalty) 또는 제약조건(Constraint)을 도입한다. L2 정규화(L2 Regularization)는 일반적으로 매개변수 값의 제곱합(Sum of Squared Parameter Values)에 비례하는 페널티를 추가하여 과도하게 큰 가중치의 형성을 억제한다. 가중치 감쇠(Weight Decay)도 마찬가지로 최적화 과정을 통해 더 작은 매개변수 크기를 유도한다. 다만 적응형 최적화 알고리즘(Adaptive Optimization Algorithm)을 사용하는 경우 분리형 가중치 감쇠(Decoupled Weight Decay)는 L2 손실 페널티(L2 Loss Penalty)와 수학적으로 구별된다.

드롭아웃(Dropout)은 학습 과정에서 선택된 신경망 활성화 값(Neural Activation)을 무작위로 비활성화하는 또 다른 널리 사용되는 정규화 기법이다. 순환 아키텍처에서는 입력 표현(Input Representation), 출력 표현(Output Representation), 적층 순환 계층(Stacked Recurrent Layer) 사이의 연결에 드롭아웃을 적용할 수 있다. 특정 특징(Feature)이나 은닉 유닛(Hidden Unit)에 대한 과도한 의존성을 방지함으로써 드롭아웃은 순차 관측값의 변화에도 효과적으로 유지되는 분산 표현(Distributed Representation)을 신경망이 학습하도록 유도한다.

순환 연결(Recurrent Connection)에 드롭아웃을 직접 적용하는 경우에는 추가적인 주의가 필요하다. 모든 시간 단계에서 드롭아웃 마스크(Dropout Mask)를 독립적으로 변경하면 과거 정보 전파(Historical Information Propagation)가 방해받을 수 있기 때문이다. 변분 드롭아웃(Variational Dropout) 접근 방식은 일반적으로 하나의 시퀀스에서 시간 차원(Temporal Dimension) 전체에 걸쳐 동일한 드롭아웃 마스크를 재사용한다. 이러한 전략은 정규화를 도입하면서 더욱 일관된 순환 동역학(Consistent Recurrent Dynamics)을 유지하지만, 그 효과성은 아키텍처, 드롭아웃 적용 위치(Dropout Placement), 선택된 확률(Selected Probability)에 따라 달라진다.

조기 종료(Early Stopping)는 검증 성능(Validation Performance)이 더 이상 향상되지 않을 때 학습을 종료하는 실질적인 정규화 방법을 제공한다. 신경망이 학습 데이터에 특화된 시간적 패턴(Training-Specific Temporal Pattern)에 계속 적응하도록 허용하는 대신, 조기 종료는 우수한 검증 결과(Favorable Validation Result)와 관련된 모델 체크포인트(Model Checkpoint)를 보존한다. 순차 데이터 응용 분야(Sequential Application)에서는 시간적 데이터 누출(Temporal Leakage)을 방지하고 성능 측정(Performance Measurement)이 실제적인 일반화 조건(Realistic Generalization Condition)을 반영하도록 검증 데이터셋(Validation Dataset)을 신중하게 구성해야 한다.

기울기 클리핑, 초기화, 정규화의 효과성은 선택된 최적화 알고리즘과 학습률 구성(Learning-Rate Configuration)에도 영향을 받는다. Adam과 AdamW 같은 적응형 최적화 알고리즘(Adaptive Optimizer)은 순환 학습에 자주 사용되며, 학습률 스케줄링(Learning-Rate Scheduling)은 학습이 진행됨에 따라 수렴(Convergence)을 개선할 수 있다. 그러나 적응형 최적화(Adaptive Optimization)만으로는 불안정한 순환 동역학(Unstable Recurrent Dynamics)을 제거할 수 없으며, 지나치게 강한 정규화(Excessively Aggressive Regularization)는 관련된 과거 정보를 유지하는 신경망의 능력을 약화시킬 수 있다.

체계적인 최적화 절차(Systematic Optimization Procedure)는 학습 및 검증 손실(Training and Validation Loss), 기울기 노름, 클리핑 빈도(Clipping Frequency), 은닉 상태 크기(Hidden-State Magnitude), 서로 다른 시퀀스 길이에 대한 성능을 모니터링해야 한다. 한 번에 하나의 최적화 전략을 변경하는 통제된 실험(Controlled Experiment)은 불안정한 학습(Unstable Training)이나 불충분한 일반화(Insufficient Generalization)의 원인을 식별하는 데 도움을 줄 수 있다. 수치적 안정성의 향상이 반드시 장기 의존성 학습(Long-Term Dependency Learning)의 향상으로 이어지는 것은 아니기 때문에 이러한 평가(Evaluation)는 특히 중요하다.

기존 RNN의 최적화 전략은 안정적이고 재현 가능한 순차 학습(Stable and Reproducible Sequential Learning)을 위한 실질적인 기반(Practical Foundation)을 형성한다. 기울기 클리핑은 과도한 기울기 증폭(Excessive Gradient Amplification)을 제한하고, 적절한 초기화는 순환 계산의 시작 조건(Starting Condition)을 개선하며, 정규화는 이전에 관측되지 않은 시퀀스에 대한 일반화(Generalization to Unseen Sequences)를 지원한다. 이러한 기법들은 기본 순환 신경망의 근본적인 한계(Fundamental Limitation)를 완전히 제거할 수는 없지만, 상호 연계된 적용(Coordinated Application)을 통해 학습 신뢰성(Training Reliability)을 향상시키고 더욱 발전된 순환 아키텍처(Advanced Recurrent Architecture)를 평가하기 위한 기준(Baseline)을 제공한다.

## 02.07 Bidirectional RNN

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

양방향 순환 신경망(Bidirectional Recurrent Neural Network, BiRNN)은 순차 정보(Sequential Information)를 순방향(Forward Direction)과 역방향(Backward Direction)으로 모두 처리하도록 설계된 기존 순환 신경망(Recurrent Neural Network, RNN)의 확장 형태이다. 이전 관측값(Preceding Observation)을 사용하여 은닉 표현(Hidden Representation)을 구성하는 단방향 순환 신경망(Unidirectional RNN)과 달리, 양방향 아키텍처(Bidirectional Architecture)는 사용 가능한 입력 시퀀스(Input Sequence) 내에서 이전 관측값과 이후 관측값(Subsequent Observation)의 정보를 모두 통합한다.

양방향 순환 처리(Bidirectional Recurrent Processing)의 근본적인 동기(Motivation)는 개별 시퀀스 요소(Sequence Element)의 해석이 주변 문맥(Surrounding Context)에 의존하는 경우가 많다는 관찰에서 비롯된다. 자연어 처리(Natural Language Processing, NLP)에서 단어의 의미는 해당 단어의 앞과 뒤에 등장하는 단어들에 의해 영향을 받을 수 있다. 마찬가지로 신호 처리(Signal Processing)에서는 특정 관측값을 해석하기 위해 인접한 시간 영역(Neighboring Temporal Region)의 정보가 필요할 수 있다.

양방향 순환 신경망은 동일한 입력 시퀀스에서 동작하는 두 개의 독립적인 순환 신경망(Independent Recurrent Network)으로 구성된다. 순방향 순환 신경망(Forward Recurrent Network)은 원래의 시간 순서(Original Temporal Order)에 따라 관측값을 처리하는 반면, 역방향 순환 신경망(Backward Recurrent Network)은 역순의 시간 순서(Reverse Temporal Order)에 따라 관측값을 처리한다. 각 신경망은 자체적인 은닉 상태(Hidden State)와 학습 가능한 매개변수(Trainable Parameter)를 유지하여 각각의 처리 방향(Processing Direction)에 대응하는 표현을 형성할 수 있다.

T개의 관측값을 포함하는 입력 시퀀스에서 순방향 순환 신경망은 첫 번째 시간 단계(Time Step)에서 시작하여 마지막 시간 단계까지 진행한다. 각 위치에서 은닉 상태는 현재 관측값(Current Observation)과 이전 관측값의 정보를 통합한다. 이러한 계산 구조(Computational Structure)는 기존 단방향 순환 신경망의 구조와 동일하며, 각 시퀀스 위치(Sequence Position)에서 사용 가능한 과거 문맥(Historical Context)에 대한 표현을 제공한다.

역방향 순환 신경망은 마지막 시간 단계에서 시작하여 첫 번째 시간 단계까지 진행한다. 은닉 상태는 현재 관측값과 시간 순서상 다음 위치(Next Chronological Position)에 대응하는 은닉 상태를 사용하여 갱신된다. 결과적으로 역방향 표현(Backward Representation)은 원래 시퀀스에서 이후에 발생하는 관측값의 정보를 통합하며, 순방향 순환 신경망에서는 사용할 수 없는 문맥 정보(Contextual Information)를 제공한다.

순방향 은닉 상태 전이(Forward Hidden-State Transition)는 수학적으로 h⃗ₜ = φ(W⃗ₓₕxₜ + W⃗ₕₕh⃗ₜ₋₁ + b⃗ₕ)로 표현할 수 있으며, 여기서 φ는 비선형 활성화 함수(Nonlinear Activation Function)를 나타낸다. 역방향 상태 전이(Backward State Transition)는 h⃖ₜ = φ(W⃖ₓₕxₜ + W⃖ₕₕh⃖ₜ₊₁ + b⃖ₕ)로 표현된다. 두 방정식은 독립적인 가중치 행렬(Independent Weight Matrix)과 편향 벡터(Bias Vector)를 사용하여 각각의 처리 방향이 동일한 입력 관측값으로부터 서로 다른 시간적 관계(Temporal Relationship)를 학습할 수 있도록 한다.

순방향 및 역방향 신경망에서 생성된 은닉 표현은 서로 대응하는 시퀀스 위치에서 결합된다. 연결(Concatenation)은 가장 일반적으로 사용되는 결합 방법(Combination Method)으로, 양쪽 방향의 문맥(Directional Context)을 모두 포함하는 통합 표현(Unified Representation)을 생성한다. 각 순환 방향의 은닉 크기(Hidden Size)가 H인 경우 연결된 표현(Concatenated Representation)의 차원(Dimensionality)은 2H가 되며, 후속 신경망 계층(Subsequent Neural Network Layer)을 구성할 때 이를 고려해야 한다.

대안적인 표현 융합 방법(Representation Fusion Method)에는 요소별 덧셈(Element-Wise Addition), 평균화(Averaging), 학습 가능한 선형 변환(Learned Linear Transformation)이 포함된다. 덧셈과 평균화는 기존 은닉 차원(Hidden Dimensionality)을 유지하지만 방향별 정보(Direction-Specific Information)를 구별하는 능력을 감소시킬 수 있다. 연결은 두 순환 방향의 개별적인 기여(Individual Contribution)를 보존하는 반면, 학습 기반 융합 메커니즘(Learned Fusion Mechanism)은 모델 복잡도(Model Complexity)가 증가하는 대신 추가적인 유연성(Flexibility)을 제공한다.

양방향 순환 신경망의 출력 계층(Output Layer)은 관련된 각 시퀀스 위치에서 결합된 은닉 표현(Combined Hidden Representation)을 입력받는다. 시퀀스 레이블링 작업(Sequence Labeling Task)에서는 각각의 결합된 표현에 출력 변환(Output Transformation)이 독립적으로 적용된다. 시퀀스 분류 작업(Sequence Classification Task)에서는 최종 방향별 상태(Final Directional State) 또는 집계된 은닉 표현(Aggregated Hidden Representation)을 사용하여 입력 시퀀스 전체에 분포된 문맥 정보를 반영하는 단일 예측값(Single Prediction)을 생성할 수 있다.

양방향 순환 신경망의 학습(Training)은 두 순환 방향에 대한 순방향 계산(Forward Computation)을 수행하고, 결합된 출력(Combined Output)을 기반으로 손실(Loss)을 계산하는 과정을 포함한다. 이후 각각의 순환 신경망에 대해 해당 계산 의존성(Computational Dependency)에 따라 시간 역전파(Backpropagation Through Time, BPTT)가 적용된다. 두 방향은 독립적인 순환 매개변수(Recurrent Parameter)를 유지하지만, 공유된 예측 목적(Shared Prediction Objective)과 손실 함수(Loss Function)를 통해 최적화(Optimization)가 상호 연계되어 수행된다.

순방향 및 역방향 순환 신경망은 기존 RNN과 관련된 기울기 소실 문제(Vanishing Gradient Problem)와 기울기 폭발 문제(Exploding Gradient Problem)에 여전히 취약하다. 양방향 처리(Bidirectional Processing)는 문맥 정보에 대한 접근성(Contextual Accessibility)을 향상시키지만, 긴 시간적 거리(Temporal Distance)에 걸쳐 기울기를 전파하는 어려움을 근본적으로 제거하지는 못한다. 따라서 기울기 클리핑(Gradient Clipping), 직교 초기화(Orthogonal Initialization), 적절한 정규화(Regularization)와 같은 최적화 전략(Optimization Strategy)은 안정적인 학습(Stable Training)을 달성하는 데 여전히 중요하다.

현대적인 딥러닝 프레임워크(Deep Learning Framework)는 양방향 순환 아키텍처(Bidirectional Recurrent Architecture)에 대한 내장 지원 기능(Built-in Support)을 제공한다. 파이토치(PyTorch)에서는 torch.nn.RNN의 bidirectional 매개변수를 활성화하여 양방향 기본 순환 신경망(Bidirectional Vanilla RNN)을 구성할 수 있다. 텐서플로(TensorFlow)와 케라스(Keras)는 SimpleRNN을 포함한 호환 가능한 순환 계층(Recurrent Layer)에 적용할 수 있는 Bidirectional 래퍼(Wrapper)를 제공한다. 이러한 인터페이스(Interface)는 방향별 계산(Directional Computation)의 관리와 은닉 표현의 결합을 단순화한다.

파이토치에서 배치 우선 구성(Batch-First Configuration)을 사용하는 경우, 양방향 순환 신경망의 출력 텐서(Output Tensor)는 일반적으로 (B, T, 2H)의 차원을 가지며, 여기서 B는 배치 크기(Batch Size), T는 시퀀스 길이(Sequence Length), H는 각 방향의 은닉 크기를 나타낸다. 최종 은닉 상태 텐서(Final Hidden-State Tensor)는 (2L, B, H)의 차원을 가지며, 여기서 L은 순환 계층의 수(Number of Recurrent Layers)를 나타낸다. 이러한 차원은 각 계층 내부에 두 개의 순환 방향(Recurrent Direction)이 존재한다는 사실을 반영한다.

양방향 출력(Bidirectional Output)에서 시퀀스 수준 표현(Sequence-Level Representation)을 추출하려면 시간적 정렬(Temporal Alignment)을 신중하게 고려해야 한다. 최종 순방향 은닉 상태(Final Forward Hidden State)는 시퀀스의 시작부터 끝까지 처리된 관측값을 요약하며, 최종 역방향 은닉 상태(Final Backward Hidden State)는 반대 방향으로 처리된 관측값을 요약한다. 단순히 시간 순서상 마지막 위치(Last Chronological Position)의 출력을 선택하는 것만으로는 두 방향의 완전한 요약 표현(Complete Directional Summary)을 모두 확보할 수 있는 것은 아니다.

가변 길이 시퀀스 처리(Variable-Length Sequence Processing)는 추가적인 구현 고려사항(Implementation Consideration)을 발생시킨다. 균일한 배치 차원(Uniform Batch Dimension)을 구성하기 위해 시퀀스에 패딩(Padding)을 적용하는 경우, 역방향 순환 계산(Backward Recurrent Computation)은 실제 시퀀스 경계(Actual Sequence Boundary)를 고려해야 한다. 적절한 마스킹(Masking)이나 압축 시퀀스 처리(Packed-Sequence Processing)가 적용되지 않으면 패딩 값(Padding Value)이 은닉 표현에 영향을 미칠 수 있다. 올바른 시퀀스 길이 관리(Sequence-Length Management)는 두 순환 방향이 인위적인 패딩 위치(Artificial Padding Position)가 아닌 의미 있는 관측값을 대상으로 동작하도록 보장한다.

양방향 순환 아키텍처는 일반적으로 각 방향의 은닉 크기가 동일한 단방향 아키텍처(Unidirectional Architecture)보다 더 많은 학습 가능한 매개변수와 계산 자원(Computational Resource)을 필요로 한다. 두 개의 독립적인 순환 신경망이 입력 시퀀스를 처리하기 때문에 순환 계산량(Recurrent Computation)과 중간 활성화 값 저장량(Intermediate Activation Storage)은 대략 두 배로 증가한다. 증가된 표현 차원(Representation Dimensionality)은 후속 예측 계층(Downstream Prediction Layer)에서도 추가적인 계산 요구사항(Computational Requirement)을 발생시킬 수 있다.

자연어 처리(Natural Language Processing)는 양방향 순환 신경망이 가장 널리 활용되어 온 대표적인 응용 분야(Application Domain) 중 하나이다. 개체명 인식(Named Entity Recognition, NER), 품사 태깅(Part-of-Speech Tagging, POS Tagging), 시퀀스 분류(Sequence Classification)와 같은 작업은 개별 단어의 양쪽에 존재하는 정보를 통합하는 문맥 표현(Contextual Representation)의 이점을 활용할 수 있다. 양방향 처리를 통해 모호한 언어 요소(Ambiguous Linguistic Element)를 주변의 문법적 구조(Grammatical Structure)와 의미적 관계(Semantic Relationship)를 사용하여 해석할 수 있다.

양방향 순환 신경망은 전체 녹음 데이터(Complete Recording) 또는 충분히 긴 오디오 구간(Audio Segment)을 사용할 수 있는 경우 음성 인식(Speech Recognition)과 오디오 신호 분석(Audio Signal Analysis)에도 적용할 수 있다. 음향 관측값(Acoustic Observation)은 독립적으로 검사할 경우 모호할 수 있지만, 이전 및 이후의 음향 문맥(Acoustic Context)을 활용하면 해석 성능을 향상시킬 수 있다. 따라서 양방향 표현은 오프라인 음성 인식(Offline Speech Recognition)과 오디오 분류(Audio Classification)를 위한 더욱 풍부한 정보를 포함하는 시간적 특징 추출(Temporal Feature Extraction)을 지원한다.

시계열 분석(Time Series Analysis)에서 양방향 순환 신경망은 이상 탐지(Anomaly Detection), 결측값 복원(Missing-Value Reconstruction), 과거 이벤트 분류(Historical Event Classification)와 같은 사후 분석 작업(Retrospective Task)에 특히 유용하다. 특정 시점의 이전과 이후에 발생하는 관측값은 기반 시스템 동작(Underlying System Behavior)에 대한 상호 보완적인 근거(Complementary Evidence)를 제공할 수 있다. 그러나 실제 예측 시점(Intended Prediction Time)에 사용할 수 없는 미래 관측값(Future Observation)은 입력 정보에 포함되어서는 안 된다.

로보틱스(Robotics)와 산업 자동화 시스템(Industrial Automation System)은 오프라인 궤적 분석(Offline Trajectory Analysis), 기록된 센서 시퀀스 해석(Recorded Sensor Sequence Interpretation), 운영 이벤트 인식(Operational Event Recognition)을 위해 양방향 순환 신경망을 활용할 수 있다. 이후 관측값의 정보는 이전 움직임(Earlier Movement)이나 장비 상태(Equipment Condition)에 대한 해석을 개선할 수 있다. 이러한 응용 분야는 즉각적인 제어 명령(Immediate Control Command)을 생성하는 것이 아니라 완료된 운영 시퀀스(Completed Operational Sequence)를 분석하는 것이 목적인 경우에 특히 적합하다.

양방향 순환 아키텍처의 근본적인 한계(Fundamental Limitation)는 이후 입력 관측값(Subsequent Input Observation)에 대한 의존성(Dependency)이다. 실시간 응용 분야(Real-Time Application)에서는 예측값을 생성해야 하는 시점에 이러한 관측값을 아직 사용할 수 없을 수 있다. 결과적으로 제한 없는 양방향 처리(Unrestricted Bidirectional Processing)는 일반적으로 엄격한 인과적 추론(Strictly Causal Inference), 즉각적인 자율 제어(Immediate Autonomous Control), 엄격한 응답 시간 요구사항(Stringent Response-Time Requirement)이 적용되는 스트리밍 응용 분야(Streaming Application)에 적합하지 않다.

제한된 문맥 기반 양방향 처리(Limited-Context Bidirectional Processing)는 문맥의 완전성(Contextual Completeness)과 추론 지연시간(Inference Latency) 사이에서 가능한 절충안(Compromise)을 제공한다. 전체 시퀀스를 처리하는 대신, 신경망은 제한된 양의 이후 정보를 포함하는 유한한 관측 윈도우(Finite Observation Window)에서 동작한다. 이러한 접근 방식은 부분적인 역방향 문맥화(Partial Backward Contextualization)를 가능하게 하는 동시에 예측 가능한 처리 지연(Predictable Processing Delay)을 발생시키므로, 제한적인 지연시간을 허용하는 응용 분야에서 유용하다.

양방향 처리는 양방향 장단기 기억 신경망(Bidirectional Long Short-Term Memory, BiLSTM)과 양방향 게이트 순환 유닛(Bidirectional Gated Recurrent Unit, BiGRU)을 포함하는 더욱 발전된 순환 아키텍처(Advanced Recurrent Architecture)에도 통합할 수 있다. 이러한 아키텍처는 양방향 문맥 학습(Bidirectional Contextual Learning)과 정보 유지(Information Retention) 및 기울기 전파(Gradient Propagation)를 향상시키는 게이팅 메커니즘(Gating Mechanism)을 결합한다. 그럼에도 불구하고 역방향 시퀀스 처리(Backward Sequence Processing)와 관련된 계산적 제약(Computational Constraint)과 인과적 제약(Causal Constraint)은 여전히 존재한다.

양방향 순환 신경망을 평가(Evaluation)하려면 일관된 실험 조건(Consistent Experimental Condition)에서 적절한 단방향 기준 모델(Unidirectional Baseline)과 비교해야 한다. 예측 정확도(Prediction Accuracy), 매개변수 수(Parameter Count), 계산 비용(Computational Cost), 메모리 사용량(Memory Consumption), 추론 지연시간을 종합적으로 고려해야 한다. 또한 검증 절차(Validation Procedure)는 추론 과정에서 역방향 문맥 정보(Backward Contextual Information)를 실제로 사용할 수 있는지를 확인해야 하며, 특히 예측(Forecasting)이나 실시간 의사결정 응용 분야(Real-Time Decision-Making Application)를 평가할 때 이러한 사항이 중요하다.

양방향 순환 신경망은 과거 관측값(Historical Observation)과 이후 관측값으로부터 모두 표현을 구성함으로써 기존 순환 학습(Conventional Recurrent Learning)을 확장한다. 상호 보완적인 방향별 문맥(Complementary Directional Context)을 통합하는 능력은 전체 입력 시퀀스(Complete Input Sequence)를 사용할 수 있는 환경에서 순차적 관계(Sequential Relationship)의 모델링 성능을 향상시킨다. 이러한 아키텍처의 구조, 계산 요구사항, 최적화 동작(Optimization Behavior), 인과적 한계(Causal Limitation)에 대한 이해는 더욱 발전된 순환 모델(Advanced Recurrent Model)과 문맥 인식 시퀀스 모델링(Context-Aware Sequence Modeling)을 위한 중요한 기반을 제공한다.

## 02.08 Stacked RNN

![](images/image9.png){width="7.268055555555556in" height="7.268055555555556in"}

적층 순환 신경망(Stacked Recurrent Neural Network, Stacked RNN)은 더욱 깊은 시간적 표현(Deep Temporal Representation)을 구성하기 위해 여러 순환 계층(Recurrent Layer)을 순차적으로 배치한 기존 순환 신경망(Recurrent Neural Network, RNN)의 확장 형태이다. 단일 순환 계층(Single Recurrent Layer)을 통해 입력 시퀀스(Input Sequence)를 처리하는 대신, 적층 아키텍처(Stacked Architecture)는 연속적인 순환 계산(Recurrent Computation) 계층을 통해 순차 관측값(Sequential Observation)을 변환하여 복잡한 시간적 관계(Complex Temporal Relationship)를 모델링하는 능력을 향상시킨다.

적층 순환 아키텍처(Stacked Recurrent Architecture)의 근본적인 동기(Motivation)는 계층적 표현 학습(Hierarchical Representation Learning)의 원리에서 비롯된다. 단일 순환 계층은 국소적인 시간적 패턴(Local Temporal Pattern), 문맥적 관계(Contextual Relationship), 작업 특화 정보(Task-Specific Information)를 동시에 포착해야 한다. 이러한 역할을 여러 순환 계층에 분산함으로써 적층 순환 신경망은 순차 데이터(Sequential Data)에 대해 더욱 특화되고 점진적으로 추상화된 표현(Abstract Representation)을 형성할 수 있다.

적층 순환 신경망은 두 개 이상의 순환 계층으로 구성되며, 각각의 계층은 자체적인 은닉 상태(Hidden State)와 학습 가능한 매개변수(Trainable Parameter)를 유지한다. 첫 번째 순환 계층(First Recurrent Layer)은 원래의 입력 시퀀스(Original Input Sequence)를 전달받으며, 후속 계층(Subsequent Layer)은 이전 계층에서 생성된 은닉 상태 출력 시퀀스(Hidden-State Output Sequence)를 전달받는다. 이러한 구성은 개별 계층 내부의 시간적 연결(Temporal Connection)과 순환 아키텍처의 인접 계층(Adjacent Layer) 사이의 수직적 연결(Vertical Connection)을 모두 도입한다.

첫 번째 순환 계층은 주로 원시 순차 관측값(Raw Sequential Observation)을 초기 시간적 표현(Initial Temporal Representation)으로 변환한다. 응용 분야(Application Domain)에 따라 이러한 관측값은 수치형 센서 측정값(Numerical Sensor Measurement), 단어 임베딩(Word Embedding), 음향 특징(Acoustic Feature), 시각 특징 벡터(Visual Feature Vector)로 구성될 수 있다. 생성된 은닉 상태는 현재 입력(Current Input)과 이전 관측값(Preceding Observation) 사이의 관계를 인코딩(Encoding)하며, 상위 순환 계층(Higher Recurrent Layer)에서 처리할 수 있는 학습된 표현(Learned Representation)을 제공한다.

후속 순환 계층은 원래 관측값(Original Observation)을 직접 처리하는 대신 하위 계층(Lower Layer)에서 생성된 표현을 대상으로 동작한다. 각각의 상위 계층(Higher Layer)은 이전 계층의 현재 출력(Current Output)과 자체적인 이전 은닉 상태(Previous Hidden State)를 결합한다. 이러한 메커니즘(Mechanism)을 통해 신경망은 추가적인 시간적 변환(Temporal Transformation)을 수행하고, 유사한 은닉 차원(Hidden Dimensionality)을 가진 단일 순환 계층으로 표현하기 어려운 관계를 포착할 수 있다.

적층 순환 신경망의 수학적 공식화(Mathematical Formulation)는 계층 인덱스(Layer Index)를 도입하여 기존 순환 상태 전이 방정식(Recurrent State Transition Equation)을 확장한다. 첫 번째 순환 계층의 은닉 상태 전이(Hidden-State Transition)는 hₜ⁽¹⁾ = φ(Wₓₕ⁽¹⁾xₜ + Wₕₕ⁽¹⁾hₜ₋₁⁽¹⁾ + b⁽¹⁾)로 표현된다. 이러한 방정식은 원래 입력과 이전 은닉 상태가 결합되어 첫 번째 수준의 시간적 표현(First-Level Temporal Representation)을 생성하는 방식을 설명한다.

계층 인덱스가 l인 상위 순환 계층에서 은닉 상태 전이는 hₜ⁽ˡ⁾ = φ(Wₓₕ⁽ˡ⁾hₜ⁽ˡ⁻¹⁾ + Wₕₕ⁽ˡ⁾hₜ₋₁⁽ˡ⁾ + b⁽ˡ⁾)로 표현된다. 이전 계층에서 생성된 현재 은닉 표현(Current Hidden Representation)은 원래의 입력 관측값(Input Observation)을 대체한다. 따라서 각각의 계층은 동일한 시간 단계(Time Step)에서 하위 수준의 시간적 표현(Lower-Level Temporal Representation)으로부터 정보를 전달받으면서 독립적인 순환 상태(Independent Recurrent State)를 유지한다.

적층 순환 신경망의 계산 구조(Computational Structure)는 시간적 깊이(Temporal Depth)와 아키텍처 깊이(Architectural Depth)의 결합으로 이해할 수 있다. 시간적 깊이는 순환 계산이 수행되는 시간 단계의 수에 대응하며, 아키텍처 깊이는 순환 계층의 수(Number of Recurrent Layers)에 대응한다. 이러한 두 가지 차원(Dimension)은 정보 전파(Information Propagation), 기울기 계산(Gradient Computation), 계층적 표현 학습의 복잡도(Complexity)를 공동으로 결정한다.

계층적 시간 표현 학습(Hierarchical Temporal Representation Learning)은 적층 순환 아키텍처의 중요한 잠재적 장점(Potential Advantage)이다. 하위 순환 계층은 비교적 국소적인 패턴(Local Pattern)에 민감하게 반응할 수 있으며, 상위 계층은 더욱 광범위한 문맥적 관계(Broader Contextual Relationship)와 관련된 표현을 형성할 수 있다. 그러나 이러한 특화(Specialization)는 단순한 계층 적층(Layer Stacking)만으로 명시적으로 보장되는 것은 아니며, 학습 목적(Training Objective), 데이터셋 특성(Dataset Characteristic), 신경망 구성(Network Configuration), 최적화 과정(Optimization Process)에 따라 달라진다.

각 순환 계층의 은닉 크기(Hidden Size)는 내부 표현(Internal Representation)의 차원(Dimensionality)을 결정한다. 적층 아키텍처는 모든 계층에서 동일한 은닉 크기를 사용하거나 표현 요구사항(Representational Requirement)에 따라 서로 다른 차원을 사용할 수 있다. 은닉 크기를 증가시키면 개별 계층의 용량(Layer Capacity)이 확장되는 반면, 계층의 수를 증가시키면 추가적인 비선형 변환(Nonlinear Transformation)이 도입된다. 이러한 접근 방식은 모델 용량(Model Capacity)을 증가시키기 위한 서로 다른 메커니즘을 제공한다.

매개변수 공유(Parameter Sharing)는 적층 순환 신경망의 근본적인 특성(Fundamental Property)으로 유지된다. 각각의 순환 계층 내부에서는 동일한 가중치 행렬(Weight Matrix)과 편향 벡터(Bias Vector)가 모든 시간 단계에 걸쳐 반복적으로 적용된다. 그러나 서로 다른 순환 계층은 일반적으로 독립적인 매개변수 집합(Independent Parameter Set)을 유지한다. 이러한 구분을 통해 각각의 계층은 기존 순환 아키텍처의 특징인 시간적 매개변수 공유 메커니즘(Temporal Parameter-Sharing Mechanism)을 유지하면서 특화된 변환(Specialized Transformation)을 학습할 수 있다.

추가적인 순환 계층이 도입됨에 따라 학습 가능한 매개변수의 수(Number of Trainable Parameters)가 증가한다. 입력 차원(Input Dimension)이 D이고 은닉 크기가 H인 기본 순환 신경망 계층(Vanilla RNN Layer)에서 단일 편향 벡터(Single Bias Vector)를 사용하는 경우 기본 순환 매개변수의 수(Basic Recurrent Parameter Count)는 HD + H² + H이다. 동일한 은닉 크기를 사용하는 후속 계층에서는 추가적인 출력 변환(Output Transformation)과 프레임워크별 편향 구성(Framework-Specific Bias Configuration)을 제외할 때 해당 매개변수의 수가 계층당 2H² + H가 된다.

적층 순환 신경망의 출력 생성 메커니즘(Output Generation Mechanism)은 의도된 학습 작업(Learning Task)에 따라 달라진다. 시퀀스 분류(Sequence Classification)에서는 최상위 순환 계층(Highest Recurrent Layer)의 마지막 유효 은닉 상태(Final Valid Hidden State)를 분류 헤드(Classification Head)로 전달할 수 있다. 시퀀스 레이블링(Sequence Labeling)이나 시계열 예측(Time Series Prediction)에서는 최상위 계층의 전체 은닉 상태 출력 시퀀스를 시간 의존적 예측값(Time-Dependent Prediction)으로 변환할 수 있다. 또한 응용 분야에서 다중 수준 정보(Multilevel Information)를 요구하는 경우 중간 계층 표현(Intermediate Layer Representation)을 활용할 수도 있다.

현대적인 딥러닝 프레임워크(Deep Learning Framework)는 적층 순환 아키텍처에 대한 내장 지원 기능(Built-in Support)을 제공한다. 파이토치(PyTorch)의 torch.nn.RNN 모듈(Module)은 개발자가 num_layers 매개변수를 사용하여 여러 순환 계층을 구성할 수 있도록 한다. 텐서플로(TensorFlow)와 케라스(Keras)는 여러 SimpleRNN 계층을 연결하여 적층 순환 처리(Stacked Recurrent Processing)를 지원하며, 중간 계층(Intermediate Layer)은 return_sequences 매개변수를 통해 전체 출력 시퀀스(Complete Output Sequence)를 반환하도록 구성된다.

파이토치에서 배치 우선 구성(Batch-First Configuration)을 사용하는 경우, 적층 단방향 순환 신경망(Stacked Unidirectional RNN)의 입력 텐서(Input Tensor)는 일반적으로 (B, T, D)의 차원을 가지며, 여기서 B는 배치 크기(Batch Size), T는 시퀀스 길이(Sequence Length), D는 입력 차원(Input Dimensionality)을 나타낸다. 은닉 크기가 H인 L개의 순환 계층을 포함하는 신경망에서 최종 출력 시퀀스(Final Output Sequence)는 (B, T, H)의 차원을 가지며, 최종 은닉 상태 텐서(Final Hidden-State Tensor)는 (L, B, H)의 차원을 가진다.

적층 순환 신경망의 학습(Training)은 시간적 차원(Temporal Dimension)과 아키텍처 차원(Architectural Dimension) 모두에 걸친 기울기 전파(Gradient Propagation)를 필요로 한다. 시간 역전파(Backpropagation Through Time, BPTT)는 연속적인 순환 상태 전이를 통해 기울기를 계산하며, 기존 역전파(Conventional Backpropagation)는 순환 계층 사이에서 학습 신호(Learning Signal)를 전달한다. 결과적으로 생성된 계산 그래프(Computational Graph)는 여러 기울기 전파 경로(Gradient Propagation Path)를 포함하므로 단일 계층 순환 아키텍처(Single-Layer Recurrent Architecture)보다 최적화(Optimization)가 더욱 복잡해진다.

순환 아키텍처의 깊이(Recurrent Depth)가 증가함에 따라 기울기 소실 문제(Vanishing Gradient Problem)와 기울기 폭발 문제(Exploding Gradient Problem)는 더욱 심각해질 수 있다. 기울기는 반복적인 시간적 변환뿐만 아니라 연속적인 비선형 계층(Nonlinear Layer)을 통해서도 전파되어야 한다. 따라서 부적절한 초기화(Poor Initialization)나 불안정한 순환 동역학(Unstable Recurrent Dynamics)은 더욱 깊은 아키텍처(Deeper Architecture)의 효과성을 제한할 수 있다. 기울기 클리핑(Gradient Clipping), 적절한 가중치 초기화(Weight Initialization), 신중하게 선택된 학습률(Learning Rate)은 학습 안정성(Training Stability)을 향상시키기 위한 중요한 전략으로 유지된다.

추가적인 순환 계층은 모델 용량과 잠재적인 과적합 위험(Overfitting Risk)을 증가시키기 때문에 적층 순환 신경망에서는 정규화(Regularization)가 특히 중요하다. 특정 은닉 표현에 대한 과도한 의존성(Excessive Dependence)을 감소시키기 위해 인접한 순환 계층 사이에 드롭아웃(Dropout)을 적용할 수 있다. 가중치 정규화(Weight Regularization)와 조기 종료(Early Stopping)는 추가적인 일반화 이점(Generalization Benefit)을 제공할 수 있으며, 특히 학습 데이터셋(Training Dataset)에 포함된 독립적인 시퀀스(Independent Sequence)의 수가 제한적인 경우 더욱 유용하다.

더욱 깊은 아키텍처에서 정보 전파와 기울기 전파를 향상시키기 위해 순환 계층 사이에 잔차 연결(Residual Connection)을 도입할 수 있다. 잔차 연결은 연속적인 비선형 변환에만 전적으로 의존하는 대신 하위 계층 표현(Lower-Layer Representation)이 상위 계층 출력(Higher-Layer Output)에 직접적으로 기여할 수 있도록 한다. 서로 대응하는 차원이 다른 경우에는 연결된 표현(Connected Representation) 사이의 호환성(Compatibility)을 확보하기 위해 투영 변환(Projection Transformation)이 필요할 수 있다.

적층 순환 처리(Stacked Recurrent Processing)는 양방향 순환 아키텍처(Bidirectional Recurrent Architecture)와 결합할 수도 있다. 적층 양방향 순환 신경망(Stacked Bidirectional RNN)에서는 각각의 계층이 입력 시퀀스를 순방향(Forward Direction)과 역방향(Backward Direction)으로 모두 처리하며, 결합된 방향별 표현(Combined Directional Representation)이 다음 계층으로 전달된다. 이러한 구성은 문맥 모델링 능력(Contextual Modeling Capacity)을 향상시키지만, 추가적인 매개변수, 계산 비용(Computational Cost), 이후 관측값(Subsequent Observation)의 가용성(Availability)과 관련된 제약사항(Limitation)도 발생시킨다.

적층 순환 신경망의 계산 비용은 순환 계층의 수, 시퀀스 길이, 은닉 차원이 증가함에 따라 증가한다. 추가적인 계층은 학습 과정에서 더 많은 행렬 연산(Matrix Operation)과 중간 활성화 값 저장(Intermediate Activation Storage)을 필요로 한다. 최적화된 계산 커널(Optimized Computational Kernel)은 실행 효율성(Execution Efficiency)을 향상시킬 수 있지만, 각각의 계층 내부에 존재하는 순환 의존성(Recurrent Dependency)은 시간적 병렬화(Temporal Parallelization)를 지속적으로 제한한다. 따라서 아키텍처 깊이는 자원 제약형 배포(Resource-Constrained Deployment)에서 중요한 고려사항(Consideration)이 된다.

적층 순환 아키텍처는 자연어 처리(Natural Language Processing, NLP), 음성 인식(Speech Recognition), 시계열 예측(Time Series Forecasting), 산업용 센서 분석(Industrial Sensor Analysis)에 적용할 수 있다. 로보틱스(Robotics)와 자율 시스템(Autonomous System)에서는 여러 순환 계층을 통해 순차 센서 측정값(Sequential Sensor Measurement)을 활동 인식(Activity Recognition), 운영 상태 추정(Operational State Estimation), 궤적 예측(Trajectory Prediction)을 위한 점진적으로 작업 지향적인 표현(Task-Oriented Representation)으로 변환할 수 있다. 이러한 아키텍처의 실제적인 효과성(Practical Effectiveness)은 추가적인 깊이가 더욱 단순한 아키텍처보다 의미 있는 성능 향상을 제공하는지에 따라 달라진다.

적층 순환 신경망을 평가(Evaluation)하려면 서로 다른 계층 수(Layer Count), 은닉 크기, 정규화 구성(Regularization Configuration)에 대한 체계적인 비교(Systematic Comparison)가 필요하다. 예측 성능(Prediction Performance)은 매개변수 수, 학습 시간(Training Time), 메모리 사용량(Memory Consumption), 추론 지연시간(Inference Latency)과 함께 평가되어야 한다. 적층 순환 신경망은 심층 시간적 표현 학습(Deep Temporal Representation Learning)을 이해하기 위한 실질적인 기반(Practical Foundation)을 제공하며, 적층 장단기 기억 신경망(Stacked Long Short-Term Memory, Stacked LSTM)과 적층 게이트 순환 유닛(Stacked Gated Recurrent Unit, Stacked GRU)을 포함하는 더욱 발전된 모델(Advanced Model)을 위한 아키텍처적 기반(Architectural Foundation)을 확립한다.

## 02.09 RNN in Practice

![](images/image10.png){width="7.268055555555556in" height="7.268055555555556in"}

순환 신경망(Recurrent Neural Network, RNN)은 다양한 응용 분야(Application Domain)에서 순차 데이터(Sequential Data) 내부의 관계를 학습하기 위한 실질적인 프레임워크(Practical Framework)를 제공한다. 내부 은닉 상태(Internal Hidden State)를 유지하는 능력을 통해 현재 입력(Current Input)에만 의존하는 것이 아니라 이전 관측값(Previous Observation)의 정보를 예측에 통합할 수 있다. 이러한 특성으로 인해 순환 아키텍처(Recurrent Architecture)는 자연어 처리(Natural Language Processing), 시계열 분석(Time Series Analysis), 로보틱스(Robotics), 지능형 제어 시스템(Intelligent Control System)에 적용할 수 있다.

순환 신경망의 실질적인 가치(Practical Value)는 내부 표현(Internal Representation)이 특정 응용 분야에서 요구하는 시간적 관계(Temporal Relationship)를 얼마나 효과적으로 포착하는지에 따라 달라진다. 서로 다른 작업은 시퀀스 길이(Sequence Length), 과거 문맥(Historical Context), 예측 빈도(Prediction Frequency), 계산 효율성(Computational Efficiency)에 대해 서로 다른 요구사항(Requirement)을 가진다. 따라서 순환 아키텍처는 입력 데이터(Input Data)의 특성, 학습 목적(Learning Objective), 운영 환경(Operational Environment)에 따라 구성되어야 한다.

자연어 처리(Natural Language Processing, NLP)는 순환 신경망이 가장 초기부터 활용되어 온 영향력 있는 응용 분야 중 하나이다. 자연어(Natural Language)는 개별 단어의 의미가 주변 문맥(Surrounding Context)에 의존하는 순차적 관계(Sequential Relationship)를 포함한다. 단어나 토큰(Token)을 순차적으로 처리함으로써 순환 신경망은 문법적 구조(Grammatical Structure), 의미적 관계(Semantic Relationship), 언어 요소(Linguistic Element) 사이의 의존성(Dependency)을 반영하는 문맥 표현(Contextual Representation)을 구성할 수 있다.

텍스트 정보(Textual Information)를 순환 신경망에서 처리하기 전에 개별 단어나 토큰을 수치적 표현(Numerical Representation)으로 변환해야 한다. 토큰화(Tokenization)는 텍스트 시퀀스(Textual Sequence)를 계산 단위(Computational Unit)로 분할하며, 임베딩 계층(Embedding Layer)은 이러한 단위를 밀집 수치 벡터(Dense Numerical Vector)로 변환한다. 이후 순환 신경망은 임베딩 시퀀스(Embedding Sequence)를 처리하고 이전에 등장한 언어 요소와 관련된 정보를 통합하도록 은닉 상태(Hidden State)를 갱신한다.

텍스트 분류(Text Classification)는 자연어 처리에서 순환 신경망을 활용하는 대표적인 응용 분야이다. 순환 신경망은 단어 시퀀스(Word Sequence)를 처리하고 분류 계층(Classification Layer)에 전달할 수 있는 시퀀스 수준 표현(Sequence-Level Representation)을 생성한다. 이러한 다대일 아키텍처(Many-to-One Architecture)는 전체 텍스트 시퀀스에 대해 단일 예측값(Single Prediction)이 필요한 감성 분석(Sentiment Analysis), 문서 분류(Document Categorization), 의도 인식(Intent Recognition), 스팸 탐지(Spam Detection)와 같은 응용 분야를 지원한다.

시퀀스 레이블링(Sequence Labeling)은 자연어 처리의 또 다른 중요한 응용 분야이다. 텍스트 분류와 달리 시퀀스 레이블링은 입력 시퀀스(Input Sequence) 내부의 개별 토큰에 대한 예측값을 요구한다. 순환 아키텍처는 각 시간 단계(Time Step)에서 문맥 표현을 생성하여 개체명 인식(Named Entity Recognition, NER)과 품사 태깅(Part-of-Speech Tagging, POS Tagging)과 같은 작업을 지원할 수 있다. 양방향 순환 신경망(Bidirectional Recurrent Neural Network, BiRNN)은 이전 및 이후의 언어적 문맥(Linguistic Context)을 모두 사용할 수 있는 경우에 특히 유용하다.

순환 신경망은 언어 모델링(Language Modeling)과 순차적 텍스트 생성(Sequential Text Generation)에도 활용할 수 있다. 자기회귀 언어 모델(Autoregressive Language Model)에서 신경망은 이전에 처리된 토큰을 기반으로 다음 토큰(Next Token)의 확률 분포(Probability Distribution)를 추정한다. 생성 과정(Generation Process)에서는 예측된 토큰(Predicted Token)이 후속 입력(Subsequent Input)으로 반복적으로 전달된다. 기존 RNN은 이러한 메커니즘을 비교적 단순하게 구현할 수 있지만, 제한적인 장기 기억(Long-Term Memory) 능력으로 인해 긴 시퀀스에서 언어적 일관성(Linguistic Coherence)이 제한될 수 있다.

시퀀스 대 시퀀스 학습(Sequence-to-Sequence Learning, Seq2Seq)은 입력 시퀀스와 출력 시퀀스(Output Sequence) 사이의 변환을 포함하는 응용 분야로 순환 언어 처리(Recurrent Language Processing)를 확장한다. 인코더 순환 신경망(Encoder Recurrent Network)은 입력 시퀀스의 표현을 구성하며, 디코더(Decoder)는 이에 대응하는 출력 시퀀스를 생성한다. 이러한 아키텍처는 역사적으로 기계 번역(Machine Translation), 텍스트 요약(Text Summarization), 대화형 시스템(Conversational System)을 지원해 왔지만, 현대적인 어텐션 기반 아키텍처(Attention-Based Architecture)는 일반적으로 복잡한 언어 작업(Complex Language Task)에서 더욱 우수한 성능을 제공한다.

시계열 분석(Time Series Analysis)은 순환 신경망이 특히 중요한 역할을 수행하는 또 다른 주요 응용 분야이다. 시계열 데이터(Time Series Data)는 시간 순서(Chronological Order)에 따라 기록된 관측값으로 구성되며, 시간적 의존성(Temporal Dependency), 주기적 동작(Periodic Behavior), 추세(Trend), 변화하는 통계적 특성(Changing Statistical Characteristic)을 나타내는 경우가 많다. 순환 아키텍처는 모든 시간적 특징(Temporal Feature)을 명시적으로 설계하지 않고도 과거 측정값(Historical Measurement)과 이후 관측값(Subsequent Observation) 사이의 비선형 관계(Nonlinear Relationship)를 학습할 수 있다.

시계열 예측(Time Series Forecasting)은 일반적으로 과거 관측 윈도우(Historical Observation Window)를 순환 신경망에 입력하고 하나 이상의 미래 값(Future Value)을 예측하는 과정을 포함한다. 다대일 아키텍처는 단일 미래 예측값(Single Future Prediction)을 생성할 수 있으며, 다대다 아키텍처(Many-to-Many Architecture)는 여러 미래 시간 단계(Future Time Step)에 걸쳐 예측값을 생성할 수 있다. 응용 분야에는 전력 수요 예측(Electricity Demand Forecasting), 환경 모니터링(Environmental Monitoring), 생산 계획(Production Planning), 장비 상태 추정(Equipment Condition Estimation), 교통 수요 분석(Transportation Demand Analysis)이 포함된다.

다변량 시계열 모델링(Multivariate Time Series Modeling)은 여러 상호 연결된 변수(Interconnected Variable)를 포함하는 상황으로 순환 예측(Recurrent Forecasting)을 확장한다. 각각의 입력 관측값(Input Observation)은 온도(Temperature), 압력(Pressure), 진동(Vibration), 전류(Electrical Current), 운영 속도(Operational Speed)와 같은 측정값을 포함할 수 있다. 이러한 변수들을 공동으로 처리함으로써 순환 신경망은 개별 측정 스트림(Individual Measurement Stream)에만 의존하는 모델보다 더욱 풍부한 정보를 제공하는 예측값을 생성할 수 있는 시간적 관계와 변수 간 상호작용(Cross-Variable Interaction)을 학습할 수 있다.

시계열 응용 분야에서 순환 모델(Recurrent Model)을 구현할 때 데이터 전처리(Data Preprocessing)는 특히 중요하다. 측정값에는 결측값(Missing Value), 불규칙한 샘플링 간격(Irregular Sampling Interval), 일관되지 않은 수치 스케일(Inconsistent Numerical Scale), 센서 잡음(Sensor Noise)이 포함될 수 있다. 정규화(Normalization), 리샘플링(Resampling), 결측값 처리(Missing-Value Treatment), 관측 윈도우 구성(Observation-Window Construction)은 일관된 입력 표현(Consistent Input Representation)을 확립하는 데 도움을 준다. 미래 관측값으로부터 의도하지 않은 정보 누출(Information Leakage)이 발생하는 것을 방지하기 위해 전처리 매개변수(Preprocessing Parameter)는 학습 데이터(Training Data)를 사용하여 추정해야 한다.

시계열 이상 탐지(Time Series Anomaly Detection)는 정상적인 시스템 동작(Normal System Behavior)에 대한 순환 표현(Recurrent Representation)을 활용할 수도 있다. 순환 신경망은 이후 관측값을 예측하거나 관측된 시퀀스를 복원(Reconstruction)하도록 학습될 수 있으며, 이를 통해 예상 측정값(Expected Measurement)과 실제 측정값(Actual Measurement) 사이의 편차(Deviation)를 이상 지표(Anomaly Indicator)로 활용할 수 있다. 지속적이거나 비정상적으로 큰 예측 오차(Prediction Error)는 장비 성능 저하(Equipment Degradation), 비정상 운영 상태(Abnormal Operating Condition), 센서 오작동(Sensor Malfunction), 기반 시스템 동역학(Underlying System Dynamics)의 변화를 나타낼 수 있다.

순환 시계열 모델(Recurrent Time Series Model)을 평가하려면 시간적 순서(Temporal Ordering)와 예측 조건(Forecasting Condition)을 신중하게 고려해야 한다. 서로 중첩되는 관측 윈도우(Overlapping Observation Window)를 학습 데이터셋(Training Dataset)과 테스트 데이터셋(Testing Dataset)으로 무작위 분할(Random Splitting)하면 정보 누출이 발생하고 실제 성능을 잘못 나타내는 평가 결과(Misleading Performance Estimate)가 생성될 수 있다. 시간 순서 기반 분할(Chronological Splitting), 이동 윈도우 평가(Rolling-Window Evaluation), 순차 전진 검증(Walk-Forward Validation)은 순환 모델이 이전에 관측되지 않은 미래 관측값을 예측할 때 나타내는 성능을 더욱 현실적으로 평가할 수 있도록 한다.

로보틱스(Robotics)와 지능형 제어 시스템(Intelligent Control System)은 순차 학습(Sequential Learning)이 물리적 프로세스(Physical Process)와 직접적으로 상호작용하는 응용 분야이다. 로봇은 카메라(Camera), 관성 측정 장치(Inertial Measurement Unit, IMU), 라이다 센서(LiDAR Sensor), 휠 엔코더(Wheel Encoder), 기타 감지 장치(Sensing Device)로부터 관측값을 지속적으로 전달받는다. 순환 신경망은 연속적인 관측값을 내부 시간적 표현(Internal Temporal Representation)으로 통합하여 불완전한 환경 정보(Incomplete Environmental Information)에서도 인지(Perception), 상태 추정(State Estimation), 움직임 예측(Motion Prediction), 의사결정(Decision-Making)을 지원할 수 있다.

로보틱스에서 특히 중요한 응용 분야는 부분 관측 가능성(Partial Observability) 조건에서의 상태 추정이다. 개별 센서 측정값(Individual Sensor Measurement)은 로봇이나 주변 환경(Surrounding Environment)의 현재 물리적 상태(Current Physical State)를 완전하게 설명하지 못할 수 있다. 순환 신경망은 이전 관측값과 행동(Action)에 대한 은닉 표현(Hidden Representation)을 유지함으로써 단일 관측값(Single Observation)만으로는 신뢰성 있게 추론하기 어려운 움직임, 환경 변화(Environmental Change), 운영 상태(Operational Condition)를 추정하기 위한 추가적인 문맥 정보를 제공할 수 있다.

순환 신경망은 로봇 움직임 및 궤적 예측(Robot Motion and Trajectory Prediction)에도 기여할 수 있다. 과거 위치 측정값(Historical Position Measurement), 속도 추정값(Velocity Estimate), 제어 명령(Control Command), 환경 관측값(Environmental Observation)을 처리하여 이후의 움직임(Subsequent Movement)을 추정할 수 있다. 이러한 예측은 장애물 회피(Obstacle Avoidance), 인간-로봇 상호작용(Human--Robot Interaction, HRI), 내비게이션(Navigation), 동작 계획(Motion Planning)을 지원할 수 있다. 그러나 예측된 궤적(Predicted Trajectory)을 실제 운영 의사결정(Operational Decision-Making)에 활용하기 전에는 물리적 제약조건(Physical Constraint)과 불확실성(Uncertainty)을 고려하여 평가해야 한다.

학습 기반 제어 시스템(Learning-Based Control System)에서는 순차 관측값으로부터 제어 행동(Control Action)을 생성하는 정책(Policy)에 순환 아키텍처를 통합할 수 있다. 순환 정책(Recurrent Policy)은 불완전한 측정값(Incomplete Measurement), 지연된 피드백(Delayed Feedback), 변화하는 환경 조건(Changing Environmental Condition)을 보완하는 데 도움이 되는 내부 상태(Internal State)를 유지한다. 그럼에도 불구하고 학습된 순환 표현(Learned Recurrent Representation)은 본질적으로 제어 안정성(Control Stability)이나 운영 안전성(Operational Safety)을 보장하지 않으므로 독립적인 검증(Independent Validation), 안전 제약조건(Safety Constraint), 적절한 감독 메커니즘(Supervisory Mechanism)이 필요하다.

실시간 로봇 배포(Real-Time Robotic Deployment)는 추론 지연시간(Inference Latency), 계산 자원(Computational Resource), 은닉 상태 관리(Hidden-State Management)에 관한 추가적인 요구사항을 발생시킨다. 단방향 순환 아키텍처(Unidirectional Recurrent Architecture)는 미래 관측값을 필요로 하지 않기 때문에 일반적으로 인과적 스트리밍 응용 분야(Causal Streaming Application)에 더욱 적합하다. 새로운 센서 측정값이 도착할 때마다 은닉 상태를 점진적으로 갱신(Incremental Update)할 수 있으므로 전체 과거 시퀀스(Complete Historical Sequence)를 반복적으로 처리할 필요성이 감소하며, 자원 제약형 컴퓨팅 플랫폼(Resource-Constrained Computing Platform)에서의 연속적인 운영(Continuous Operation)을 지원할 수 있다.

실제 순환 신경망 구현(Practical Recurrent Implementation)은 순차 데이터 처리(Sequential Data Processing) 과정에서 발생하는 중단(Interruption)도 고려해야 한다. 통신 장애(Communication Failure), 센서 측정값 누락(Missing Sensor Measurement), 시스템 재시작(System Restart), 운영 모드 변경(Operating Mode Change)은 이전에 누적된 은닉 상태(Previously Accumulated Hidden State)를 무효화할 수 있다. 적절한 상태 초기화 메커니즘(State-Reset Mechanism), 관측 마스크(Observation Mask), 타임스탬프 처리(Timestamp Handling), 대체 동작 절차(Fallback Procedure)는 오래되거나 일관되지 않은 시간적 표현이 이후의 예측과 제어 의사결정(Control Decision)에 부정적인 영향을 미치는 것을 방지하는 데 도움을 준다.

적절한 순환 아키텍처의 선택(Architecture Selection)은 목표 응용 분야(Target Application)의 유효 시간적 의존성(Effective Temporal Dependency)과 계산 요구사항(Computational Requirement)에 따라 달라진다. 기본 순환 신경망(Vanilla RNN)은 비교적 단순하고 경량화된 기준 모델(Lightweight Baseline Model)을 제공하는 반면, 장단기 기억 신경망(Long Short-Term Memory, LSTM)과 게이트 순환 유닛(Gated Recurrent Unit, GRU)은 과거 정보 유지(Historical Information Retention)를 위한 개선된 메커니즘을 제공한다. 적층 아키텍처(Stacked Architecture)와 양방향 아키텍처(Bidirectional Architecture)는 계산적 제약(Computational Constraint)과 인과적 제약(Causal Constraint)이 허용되는 경우 추가적인 표현 유연성(Representational Flexibility)을 제공한다.

실질적인 평가(Practical Evaluation)는 예측 정확도(Prediction Accuracy)와 함께 학습 안정성(Training Stability), 메모리 사용량(Memory Consumption), 추론 지연시간, 강건성(Robustness), 변화하는 운영 조건에서의 일반화(Generalization)를 고려해야 한다. 자연어 응용 분야(Natural Language Application)는 의미 있는 문맥 이해(Contextual Understanding)를 요구하며, 시계열 응용 분야(Time Series Application)는 시간적 데이터 누출(Temporal Leakage)이 없는 신뢰성 높은 예측(Reliable Forecasting)을 요구하고, 로보틱스 응용 분야(Robotics Application)는 물리적 환경(Physical Environment)과의 신뢰성 있는 상호작용(Dependable Interaction)을 요구한다. 이러한 요구사항은 성공적인 순환 학습(Recurrent Learning)이 데이터 엔지니어링(Data Engineering), 아키텍처 선택, 최적화(Optimization), 시스템 통합(System Integration)의 상호 연계에 의존한다는 사실을 보여준다.

순환 신경망은 순차 관측값과 지능형 예측(Intelligent Prediction) 또는 의사결정 사이의 중요한 연결 관계를 확립한다. 자연어 처리, 시계열 분석, 로보틱스 및 제어(Control)에서의 응용은 학습된 시간적 상태(Learned Temporal State)를 유지하는 방식의 장점(Advantage)과 한계(Limitation)를 모두 보여준다. 이러한 실질적인 특성(Practical Characteristic)에 대한 이해는 점차 복잡해지는 디지털 환경(Digital Environment)과 물리적 환경에 대응할 수 있는 더욱 발전된 시퀀스 모델링 시스템(Advanced Sequence Modeling System)을 개발하기 위한 기반(Foundation)을 제공한다.
