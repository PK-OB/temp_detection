your_project/
├─ CMakeLists.txt                # 최상위 CMake
├─ include/                      # 공개 헤더 (다른 모듈/실행파일에서 include)
│  └─ yourproj/
│     ├─ utils.hpp               # utils의 통합 헤더(선택)
│     ├─ utils/image.hpp         # 이미지 관련 선언
│     └─ utils/math.hpp          # 수치/도움 함수 선언
├─ src/                          # 구현(.cpp)
│  ├─ utils/
│  │  ├─ image.cpp
│  │  └─ math.cpp
│  └─ main.cpp                   # 파이썬의 main.py에 해당
├─ cmake/                        # (선택) Find*.cmake 등
└─ third_party/                  # (선택) 외부 라이브러리
