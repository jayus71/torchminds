"""
基础操作测试
"""
import pytest
import torch
import torchminds


def test_import():
    """测试导入"""
    assert torchminds is not None


def test_environment_creation():
    """测试环境创建"""
    env = torchminds.default_env()
    assert env is not None


# TODO: 添加更多测试
# def test_add():
#     """测试加法"""
#     pass
