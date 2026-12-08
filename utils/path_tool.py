import os

def get_project_path():
    #获取项目的绝对路路径

    #获取本文件的绝对路径
    file_path = os.path.abspath(__file__)

    #本文件对应目录的绝对路径
    dir_path = os.path.dirname(file_path)
    #项目根目录的绝对路径
    abs_path = os.path.dirname(dir_path)

    return abs_path

def get_abs_path(path):
    #从相对路径得到绝对路径
    abs_path = get_project_path()

    return os.path.join(abs_path,path)