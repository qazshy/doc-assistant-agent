"""calc 工具：算得对，也不能被算式打穿。

这是整个项目里唯一一处 `eval`，所以安全断言必须比功能断言多。
eval 的用例在 evals 里永远测不到——那边只看准确率，不会告诉你
`__import__('os')` 有没有被挡住。
"""

import agent


class TestCalcCorrectness:
    def test_乘法(self, box):
        assert box.calc("4*100") == "4*100 = 400"

    def test_加法(self, box):
        assert box.calc("5*450+5*100") == "5*450+5*100 = 2750"

    def test_整数结果不带小数点(self, box):
        # 6/3 在 Python 里是 2.0，直接显示给用户会像精度出了问题
        assert box.calc("6/3") == "6/3 = 2"

    def test_小数结果保留(self, box):
        assert box.calc("1/3") == "1/3 = 0.3333333333333333"

    def test_括号和空格(self, box):
        assert box.calc(" ( 4 + 6 ) * 2 ") == "( 4 + 6 ) * 2 = 20"

    def test_取余(self, box):
        assert box.calc("20%3") == "20%3 = 2"


class TestCalcSafety:
    def test_挡住代码注入(self, box):
        for bad in ["__import__('os').system('dir')",
                    "open('x','w')",
                    "1 if 1 else 2",
                    "abs(-1)"]:
            out = box.calc(bad)
            assert "=" not in out, f"{bad} 竟然算出了结果：{out}"
            assert "只能算数字" in out

    def test_挡住幂运算(self, box):
        # 白名单字符集里有 *，所以 ** 能过正则；9**999999 会让 eval
        # 去算一个几十万位的整数，必须单独拦
        assert "不支持幂运算" in box.calc("9**999999")

    def test_挡住超长算式(self, box):
        assert "太长" in box.calc("1+" * 40 + "1")

    def test_挡住过大的结果(self, box):
        assert "结果太大" in box.calc("9999999*9999999")

    def test_除零不抛异常(self, box):
        assert "ZeroDivisionError" in box.calc("1/0")

    def test_纯数字不重复计算(self, box):
        # 3B 会把中间结果（2400）再丢回来算一遍，然后拿去继续乘
        out = box.calc("2400")
        assert "不需要计算" in out
        assert box.calc_used == 0, "纯数字不该消耗算数预算"


class TestCalcBudget:
    def test_最多算两次(self, box):
        assert "=" in box.calc("1+1")
        assert "=" in box.calc("2+2")
        out = box.calc("3+3")
        assert "已经做过两次" in out

    def test_预算用完后不再消耗(self, box):
        box.calc("1+1")
        box.calc("2+2")
        box.calc("3+3")
        assert box.calc_used == agent.CALC_BUDGET

    def test_算错的算式不占预算(self, box):
        box.calc("1+")          # 语法错误
        box.calc("400")         # 纯数字
        assert box.calc_used == 0
