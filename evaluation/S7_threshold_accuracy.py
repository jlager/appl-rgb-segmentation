"""S7: Dice for the fixed threshold baseline by split, species, and modality."""
import helper_functions as helpers


def main() -> None:
    caption = (
        r'Image-level Dice (\%) is reported as mean $\pm$ population standard deviation, '
        r'with the image count in parentheses. Each image has equal weight. '
        r'All species pools all images in the split, including both sorghum tray types. '
        r'RGB1 and RGB2 denote side and top views, respectively. Sorghum and Sorghum-rhizo denote standard and rhizobox trays, respectively. '
        r'A dash indicates that the split contains no images for that combination.'
    )
    headers = ['Species', r'\shortstack{All views}', r'\shortstack{RGB1}', r'\shortstack{RGB2}']
    panels = []
    for split in helpers.MAIN_SPLITS:
        data = helpers.load(('Threshold', 'threshold', 448, None), split, 'none')
        data = data.reset_index()
        rhizo = data['Modality'].str.endswith('-rhizo')
        data['Group'] = data['Species'].str.capitalize()
        data.loc[rhizo, 'Group'] += '-rhizo'
        data['View'] = data['Modality'].str.removesuffix('-rhizo')
        split_label = 'Validation' if split == 'val' else split.title()
        panel_rows = []
        for group, rows in [('All species', data), *data.groupby('Group')]:
            cells = [group]
            for view in [None, 'rgb1', 'rgb2']:
                dice = rows['Dice'] if view is None else rows.loc[rows['View'] == view, 'Dice']
                cells.append('--' if dice.empty else f'{helpers.cell(100 * dice)} ({len(dice)})')
            panel_rows.append(cells)
        panels.append(helpers.panel(f'S7. Fixed threshold segmentation accuracy: {split_label}.',
                                    caption, headers, panel_rows, f'tab:s7_{split}'))
    helpers.print_tables(panels)


if __name__ == '__main__':
    main()
