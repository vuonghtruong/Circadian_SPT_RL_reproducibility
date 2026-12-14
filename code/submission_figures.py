"""Render the original S3 artwork and number the phase supplements."""
from pathlib import Path
from PIL import Image

MAP={'FigureS10_model_phases':'FigureS9_model_phases',
     'FigureS11_model_phase_examples':'FigureS10_model_phase_examples'}

def install(f,renderer):
    original_save=f.save
    for old,new in MAP.items():renderer['HEIGHT_MM'][new]=renderer['HEIGHT_MM'][old]
    def save(fig,name):
        return original_save(fig,MAP.get(name,name))
    f.save=save
    asset=Path(__file__).resolve().parent/'assets/Original_FigureS3.png'
    with Image.open(asset) as im:
        height=175*im.height/im.width
    renderer['HEIGHT_MM']['FigureS3']=height
    def submitted_s3():
        with Image.open(asset) as source:art=source.convert('RGB').copy()
        fig=f.plt.figure(figsize=(175/25.4,height/25.4))
        ax=fig.add_axes([0,0,1,1]);ax.imshow(art,aspect='auto',interpolation='none');ax.axis('off')
        save(fig,'FigureS3')
    f.supplement3=submitted_s3
