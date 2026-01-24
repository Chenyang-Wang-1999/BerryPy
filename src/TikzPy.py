import csv
import BerryPy as BP
import os

color_list = ['blue','red','cyan','orange','white']
N_color = color_list.__len__()

tex_text = r'''
\documentclass[tikz,convert={outext=.svg,command=\unexpanded{pdf2svg \infile\space\outfile}}]{standalone}
\usepackage{amsmath}
\usepackage{tikz-network}
\begin{document}
\begin{tikzpicture}[x=1cm,y=1cm]
\Vertices[size=0.3,IdAsLabel=True,style={draw=none}]{vertices.csv}
\Edges{edges.csv}
\end{tikzpicture}
\end{document}
'''

def DrawLattice(SiteCoord:list,Coupling:list,tex_name:str="draw.tex",
                N_site:int=N_color):
    vertices = open("vertices.csv",'w')
    vertices_writer = csv.writer(vertices)
    vertices_writer.writerow(['id','x','y','color'])
    for j in range(SiteCoord.__len__()):
        vertices_writer.writerow([j,SiteCoord[j][0],SiteCoord[j][1],color_list[j%N_site]])
    vertices.close()

    edges = open("edges.csv","w")
    edges_writer = csv.writer(edges)
    edges_writer.writerow(['u','v'])
    for j in range(Coupling.__len__()):
        curr_coupling = Coupling[j]
        if(curr_coupling[0]!=curr_coupling[1]):
            edges_writer.writerow([curr_coupling[0],curr_coupling[1]])
    edges.close()

    tex = open(tex_name,"w")
    print(tex_text,file=tex)
    tex.close()
    
    os.system(r"pdflatex -shell-escape %s"%(tex_name))


