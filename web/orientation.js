// Positive turns rotate clockwise in image coordinates.
export function turnBox(box, width, height, turns) {
  if (!box) return null;
  let [l,t,r,b] = box;
  for (let i=0; i<((turns % 4)+4)%4; ++i) {
    [l,t,r,b] = [height-b,l,height-t,r];
    [width,height] = [height,width];
  }
  return [l,t,r,b];
}
