CXX = hipcc

# 默认编译参数（release）
CXX_CFLAGS = -O2 -w -std=c++14
CXX_LDFLAGS =

DIR_OBJ = gmres-cpu/obj
DIR_SRC = gmres-cpu/src
DIR_INC = gmres-cpu/inc

CPP_SRCS := $(wildcard $(DIR_SRC)/*.cpp)
MAIN_SRCS := $(filter-out $(DIR_SRC)/test.cpp, $(CPP_SRCS))
TEST_SRCS := $(filter-out $(DIR_SRC)/main.cpp, $(CPP_SRCS))

AOBJS := $(patsubst $(DIR_SRC)/%.cpp, $(DIR_OBJ)/%.o, $(MAIN_SRCS))
TOBJS := $(patsubst $(DIR_SRC)/%.cpp, $(DIR_OBJ)/%.o, $(TEST_SRCS))

DEPS := $(wildcard $(DIR_INC)/*.hpp)

LIBS = -lhipsparse -lhipblas
INCLUDES = -I./$(DIR_INC)

PROG = gmres
TEST = test

# 默认目标
all: $(PROG)

# =======================
# 调试模式：make debug
# =======================
debug: CXX_CFLAGS = -g -O0 -DDEBUG -std=c++14 -w
debug: clean $(PROG)
	@echo "✅ Build finished with DEBUG mode."

# =======================
# 通用编译规则
# =======================
$(DIR_OBJ)/%.o: $(DIR_SRC)/%.cpp
	@mkdir -p $(DIR_OBJ)
	$(CXX) -c $(CXX_CFLAGS) $(INCLUDES) $< -o $@

$(PROG): $(AOBJS)
	$(CXX) $(CXX_CFLAGS) $(INCLUDES) $^ -o $@ $(LIBS)

$(TEST): $(DIR_SRC)/test.cpp $(TOBJS) $(DEPS)
	$(CXX) $(CXX_CFLAGS) $(INCLUDES) $(TOBJS) -o $@ $(LIBS)

.PHONY: clean
clean:
	rm -f $(DIR_OBJ)/*.o $(PROG) $(TEST)
