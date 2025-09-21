CXX=hipcc
CXX_CFLAGS=-O2 -w -std=c++14
CXX_LDFLAGS=

DIR_OBJ = gmres-cpu/obj
DIR_SRC = gmres-cpu/src
DIR_INC = gmres-cpu/inc

CPP_SRCS := $(wildcard $(DIR_SRC)/*.cpp)
# 主程序源文件（排除 test.cpp）
MAIN_SRCS := $(filter-out $(DIR_SRC)/test.cpp, $(CPP_SRCS))
# 测试用源文件（排除 main.cpp 和 test.cpp）
TEST_SRCS := $(filter-out $(DIR_SRC)/main.cpp $(DIR_SRC)/test.cpp, $(CPP_SRCS))

AOBJS := $(patsubst $(DIR_SRC)/%.cpp, $(DIR_OBJ)/%.o, $(MAIN_SRCS))
TOBJS := $(patsubst $(DIR_SRC)/%.cpp, $(DIR_OBJ)/%.o, $(TEST_SRCS))

DEPS := $(wildcard $(DIR_INC)/*.hpp)

LIBS = -lhipsparse
INCLUDES = -I./$(DIR_INC)

PROG = gmres
TEST = test

# 默认目标：只生成主程序
all: $(PROG)

$(DIR_OBJ)/%.o: $(DIR_SRC)/%.cpp
	@mkdir -p $(DIR_OBJ)
	$(CXX) -c $(CXX_CFLAGS) $(INCLUDES) $< -o $@

$(PROG): $(AOBJS)
	$(CXX) $(CXX_CFLAGS) $(INCLUDES) $^ -o $@ $(LIBS)

# 单独生成 test，可执行 make test
$(TEST): $(DIR_SRC)/test.cpp $(TOBJS) $(DEPS)
	$(CXX) $(CXX_CFLAGS) $(INCLUDES) $(TOBJS) $< -o $@ $(LIBS)

.PHONY: clean
clean:
	rm -f $(DIR_OBJ)/*.o $(PROG) $(TEST)
